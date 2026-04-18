`timescale 1ns / 1ps

module requantize #(
    parameter MULTIPLIER = 32'd1000,
    parameter SHIFT = 4'd10
)(
    input wire signed [31:0] acc,
    output reg signed [7:0] q_out
);
    wire signed [63:0] scaled;
    wire signed [63:0] shifted;
    
    // Scale the accumulator by multiplier and shift right
    assign scaled = acc * $signed(MULTIPLIER);
    assign shifted = scaled >>> SHIFT;
    
    always @(*) begin
        // Saturation to INT8 limits: -128 to 127
        if (shifted > 127) begin
            q_out = 8'sd127;
        end else if (shifted < -128) begin
            q_out = -8'sd128;
        end else begin
            q_out = shifted[7:0];
        end
    end
endmodule
