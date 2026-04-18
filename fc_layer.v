`timescale 1ns / 1ps

module fc_layer #(
    parameter IN_FEATURES = 784,
    parameter OUT_FEATURES = 128,
    parameter MULTIPLIER = 32'd1000,
    parameter SHIFT = 4'd10,
    parameter RELU_EN = 1,
    parameter WEIGHT_FILE = "",
    parameter BIAS_FILE = ""
)(
    input wire clk,
    input wire rst_n,
    input wire start,
    
    // Input memory interface
    output wire [$clog2(IN_FEATURES)-1:0] in_addr,
    input wire signed [7:0] in_data,
    
    // Output memory interface
    output wire [$clog2(OUT_FEATURES)-1:0] out_addr,
    output wire signed [7:0] out_data,
    output wire out_we,
    
    output wire done
);

    // Internal Memories for Weights and Biases
    reg signed [7:0] weights [0:IN_FEATURES*OUT_FEATURES-1];
    reg signed [31:0] biases [0:OUT_FEATURES-1];

    initial begin
        if (WEIGHT_FILE != "") $readmemh(WEIGHT_FILE, weights);
        if (BIAS_FILE != "") $readmemh(BIAS_FILE, biases);
    end

    // FSM States
    localparam IDLE    = 3'd0;
    localparam COMPUTE = 3'd1;
    localparam REQUANT = 3'd2;
    localparam STORE   = 3'd3;
    localparam NEXT    = 3'd4;

    reg [2:0] state;
    reg [$clog2(IN_FEATURES):0] in_cnt;
    reg [$clog2(OUT_FEATURES):0] out_cnt;

    // We assume 1-cycle latency dual-port Block RAM behavior for the `in_data` buffer
    // provided by top module. We match this by registering weights internally.
    reg signed [7:0] w_reg;
    reg en_mac;
    reg clear_mac;

    // MAC Engine instantiation
    wire signed [31:0] mac_acc;
    mac_engine u_mac (
        .clk(clk),
        .rst_n(rst_n),
        .en(en_mac),
        .clr(clear_mac),
        .w(w_reg),
        .x(in_data), // from top-level buffer, arrives with 1 cycle delay based on our addressing
        .acc(mac_acc)
    );

    // Requantize (Add bias before requant)
    wire signed [31:0] b_data = biases[out_cnt];
    wire signed [31:0] mac_with_bias = mac_acc + b_data;
    wire signed [7:0] req_out;
    
    requantize #(
        .MULTIPLIER(MULTIPLIER),
        .SHIFT(SHIFT)
    ) u_req (
        .acc(mac_with_bias),
        .q_out(req_out)
    );

    wire signed [7:0] relu_out;
    relu u_relu (
        .in(req_out),
        .out(relu_out)
    );

    assign out_data = (RELU_EN) ? relu_out : req_out;
    assign out_addr = out_cnt[$clog2(OUT_FEATURES)-1:0];
    assign out_we   = (state == STORE);
    assign done     = (state == IDLE && out_cnt == OUT_FEATURES); // One cycle pulse to indicate completion

    assign in_addr  = in_cnt[$clog2(IN_FEATURES)-1:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            in_cnt <= 0;
            out_cnt <= 0;
            w_reg <= 0;
            en_mac <= 0;
            clear_mac <= 1;
        end else begin
            // Internal weight fetching to align with in_data which has 1-cycle latency.
            // Using in_cnt as address, out_cnt for offset.
            w_reg <= weights[out_cnt * IN_FEATURES + in_cnt];
            
            case (state)
                IDLE: begin
                    if (start) begin
                        state <= COMPUTE;
                        in_cnt <= 1;
                        out_cnt <= 0;
                        clear_mac <= 0;
                        en_mac <= 1;
                    end else begin
                        clear_mac <= 1;
                        in_cnt <= 0;
                        en_mac <= 0;
                    end
                end
                
                COMPUTE: begin
                    // in_cnt corresponds to address for the next cycle
                    if (in_cnt < IN_FEATURES) begin
                        in_cnt <= in_cnt + 1;
                        en_mac <= 1;
                    end else begin
                        en_mac <= 0;
                        state <= REQUANT;
                    end
                end
                
                REQUANT: begin
                    state <= STORE;
                end
                
                STORE: begin
                    state <= NEXT;
                    clear_mac <= 1; // Clear on edge to prepare next MAC
                end
                
                NEXT: begin
                    if (out_cnt == OUT_FEATURES - 1) begin
                         state <= IDLE;
                         out_cnt <= out_cnt + 1; // This marks completion, triggeng done
                         clear_mac <= 1;
                    end else begin
                         state <= COMPUTE;
                         out_cnt <= out_cnt + 1;
                         in_cnt <= 1; // First address to output next cycle
                         clear_mac <= 0;
                         en_mac <= 1;
                    end
                end
            endcase
            
            // Re-clear logic check if completed
            if (state == IDLE && out_cnt == OUT_FEATURES) begin
                out_cnt <= 0; // reset the completion flag after it's been active for 1 cycle
            end
        end
    end
endmodule
