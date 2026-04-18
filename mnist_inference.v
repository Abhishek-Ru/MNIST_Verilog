`timescale 1ns / 1ps

module mnist_inference (
    input wire clk,
    input wire rst_n,
    input wire start,
    
    // External Input Buffer Loading
    input wire [9:0] load_addr, // up to 783
    input wire signed [7:0] load_data,
    input wire load_en,

    // Result Output
    output wire signed [7:0] result_logits,
    output wire [3:0] result_addr,  // 0-9
    output wire result_valid,
    output wire done
);

    // Internal Buffers mapped as Block RAMs
    reg signed [7:0] input_buffer [0:783];
    reg signed [7:0] hidden_buffer [0:127];

    always @(posedge clk) begin
        if (load_en) begin
            input_buffer[load_addr] <= load_data;
        end
    end

    // FSM States
    localparam IDLE = 2'd0;
    localparam FC1  = 2'd1;
    localparam FC2  = 2'd2;
    localparam DONE = 2'd3;

    reg [1:0] state;
    
    // ----------- Layer 1 ----------- //
    wire fc1_start = (state == IDLE && start);
    wire fc1_done;
    wire [9:0] fc1_in_addr;
    wire signed [7:0] fc1_in_data;
    
    // Synchronous read (1-cycle BRAM latency)
    reg signed [7:0] fc1_in_data_reg;
    always @(posedge clk) begin
        fc1_in_data_reg <= input_buffer[fc1_in_addr];
    end
    assign fc1_in_data = fc1_in_data_reg;

    wire [6:0] fc1_out_addr;
    wire signed [7:0] fc1_out_data;
    wire fc1_out_we;

    fc_layer #(
        .IN_FEATURES(784),
        .OUT_FEATURES(128),
        .MULTIPLIER(32'd1200), // example scale for Layer 1
        .SHIFT(4'd12),
        .RELU_EN(1),
        .WEIGHT_FILE("fc1_weight.mem"),
        .BIAS_FILE("fc1_bias.mem")
    ) layer1 (
        .clk(clk),
        .rst_n(rst_n),
        .start(fc1_start),
        .in_addr(fc1_in_addr),
        .in_data(fc1_in_data),
        .out_addr(fc1_out_addr),
        .out_data(fc1_out_data),
        .out_we(fc1_out_we),
        .done(fc1_done)
    );

    // Layer 1 to Layer 2 Buffer Interconnect
    always @(posedge clk) begin
        if (fc1_out_we) begin
            hidden_buffer[fc1_out_addr] <= fc1_out_data;
        end
    end

    // ----------- Layer 2 ----------- //
    wire fc2_start = (state == FC1 && fc1_done);
    wire fc2_done;
    wire [6:0] fc2_in_addr;
    wire signed [7:0] fc2_in_data;

    reg signed [7:0] fc2_in_data_reg;
    always @(posedge clk) begin
        fc2_in_data_reg <= hidden_buffer[fc2_in_addr];
    end
    assign fc2_in_data = fc2_in_data_reg;

    wire [3:0] fc2_out_addr;
    wire signed [7:0] fc2_out_data;
    wire fc2_out_we;

    fc_layer #(
        .IN_FEATURES(128),
        .OUT_FEATURES(10),
        .MULTIPLIER(32'd900), // example scale for Layer 2
        .SHIFT(4'd11),
        .RELU_EN(0), // No ReLU on final output
        .WEIGHT_FILE("fc2_weight.mem"),
        .BIAS_FILE("fc2_bias.mem")
    ) layer2 (
        .clk(clk),
        .rst_n(rst_n),
        .start(fc2_start),
        .in_addr(fc2_in_addr),
        .in_data(fc2_in_data),
        .out_addr(fc2_out_addr),
        .out_data(fc2_out_data),
        .out_we(fc2_out_we),
        .done(fc2_done)
    );

    assign result_logits = fc2_out_data;
    assign result_addr   = fc2_out_addr;
    assign result_valid  = fc2_out_we;
    assign done          = (state == DONE);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
        end else begin
            case (state)
                IDLE: if (start) state <= FC1;
                FC1:  if (fc1_done) state <= FC2;
                FC2:  if (fc2_done) state <= DONE;
                DONE: state <= IDLE;
            endcase
        end
    end

endmodule
