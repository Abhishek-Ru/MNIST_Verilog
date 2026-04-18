`timescale 1ns / 1ps

module mac_engine (
    input wire clk,
    input wire rst_n,
    input wire en,
    input wire clr,
    input wire signed [7:0] w,
    input wire signed [7:0] x,
    output reg signed [31:0] acc
);
    wire signed [15:0] mult_out = w * x;
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc <= 32'sd0;
        end else if (clr) begin
            acc <= 32'sd0;
        end else if (en) begin
            acc <= acc + mult_out;
        end
    end
endmodule
