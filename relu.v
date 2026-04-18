`timescale 1ns / 1ps

module relu (
    input wire signed [7:0] in,
    output wire signed [7:0] out
);
    // Max(0, in)
    assign out = (in > 8'sd0) ? in : 8'sd0;
endmodule
