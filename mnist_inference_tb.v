`timescale 1ns / 1ps

module mnist_inference_tb;

    reg clk;
    reg rst_n;
    reg start;
    
    // External Input Interface
    reg [9:0] load_addr;
    reg signed [7:0] load_data;
    reg load_en;
    
    wire signed [7:0] result_logits;
    wire [3:0] result_addr;
    wire result_valid;
    wire done;
    
    mnist_inference dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .load_addr(load_addr),
        .load_data(load_data),
        .load_en(load_en),
        .result_logits(result_logits),
        .result_addr(result_addr),
        .result_valid(result_valid),
        .done(done)
    );
    
    integer input_file, output_file, r, i;
    reg [31:0] scan_data;

    // Clock generation (100 MHz)
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end
    
    initial begin
        // Initialize signals
        rst_n = 0;
        start = 0;
        load_en = 0;
        load_addr = 0;
        load_data = 0;
        
        // Wait for a few clock cycles before releasing reset
        #20 rst_n = 1;
        
        // Open IO files
        input_file = $fopen("input.txt", "r");
        output_file = $fopen("output.txt", "w");
        
        if (!input_file) begin
            $display("WARNING: Could not open input.txt!");
            $display("Make sure to generate 'input.txt', 'fc1_weight.mem', 'fc1_bias.mem', etc.");
            // We just finish here if input file is not present to avoid infinite loops,
            // but in a real testbench you might supply synthetic data
            $finish;
        end
        
        // Load input buffer with image data
        i = 0;
        while (!$feof(input_file) && i < 784) begin
            r = $fscanf(input_file, "%d\n", scan_data);
            if (r == 1) begin
                @(posedge clk);
                load_en = 1;
                load_addr = i;
                load_data = scan_data[7:0];
                i = i + 1;
            end
        end
        
        // End memory loading
        @(posedge clk);
        load_en = 0;
        
        // Start Inference
        @(posedge clk);
        start = 1;
        @(posedge clk);
        start = 0;
        
        // Wait for completion (typically ~100k cycles for 784x128 + 128x10)
        wait(done);
        
        $display("--------------------------------");
        $display("Inference Complete.");
        $display("Check output.txt for results.");
        $display("--------------------------------");
        
        $fclose(input_file);
        $fclose(output_file);
        #100 $finish;
    end
    
    // Capture outputs as they become valid
    always @(posedge clk) begin
        if (result_valid) begin
            $display("Result Logit [%d]: %d", result_addr, result_logits);
            if (output_file) begin
                $fwrite(output_file, "%d\n", result_logits);
            end
        end
    end

    // Timeout watchdog (Safety for simulation)
    initial begin
        #5000000;
        $display("TIMEOUT: Simulation took too long!");
        $finish;
    end

endmodule
