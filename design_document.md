# Quantized MNIST Inference Engine - Hardware Design Review

## 1. High-Level Architecture Explanation
The design represents a hardware-accelerated INT8 quantized inference engine for an MNIST classifier. It mimics the architecture of a PyTorch trained multi-layer perceptron (MLP) consisting of:
- **Layer 1:** 784 input neurons $\to$ 128 output neurons, followed by ReLU.
- **Layer 2:** 128 input neurons $\to$ 10 output neurons, yielding raw logits.

**Data Flow:**
1. **Load Phase**: The testbench loads the 784 INT8 inputs (a flattened 28x28 image) into the top-level buffer.
2. **Layer 1 Computing**: The FSM activates `fc_layer.v` for Layer 1. It linearly multiplies inputs by weights, and aggregates in a 32-bit `mac_engine`. The outputs are scaled, shifted, clamped (to INT8), passed through a ReLU activation, and subsequently loaded into a `hidden_buffer`.
3. **Layer 2 Computing**: Once Layer 1 completes, the top module initiates Layer 2. The computation mirrors Layer 1 except ReLU is bypassed and the resulting INT8 logits are streamed to outputs.
4. **Output Logging**: Testbench records the output logits synchronously.

---

## 2. Module-By-Module Design Explanation

### A) `mac_engine.v` (Multiply-Accumulate Engine)
- **Purpose**: Core arithmetic module. Performs a single INT8 $\times$ INT8 multiplication per clock cycle and accumulates into a 32-bit register.
- **Internal Working**: Pipelined control. Given an enable signal (`en`), the product is accumulated. When `clr` is high, the accumulator state is zeroed out.
- **Bit-Width Justification**: $8\text{ bits} + 8\text{ bits} = 16\text{ bits}$. Adding 784 values of up to 16 bits necessitates an accumulator of at minimum $\lceil\log_2 (784 \cdot 2^{16})\rceil \approx 26$ bits. A 32-bit accumulator safely completely eliminates overflow risks.

### B) `requantize.v` (Requantization Module)
- **Purpose**: Fits the 32-bit MAC accumulator back into the signed INT8 (-128 to +127) domain suitable for the next layer.
- **Requantization Equation**: $q_y = (ACC \times \text{Multiplier}) \gg \text{Shift}$
- **Internal Working**: Scales the 32-bit accumulator using a fixed-point multiplication parameter, followed by a logical right shift. It strictly bounds outputs employing upper/lower saturation logic to avoid wraparound overflow artifacts.

### C) `relu.v` (Activation Function)
- **Purpose**: Applies Rectified Linear Unit activation mathematically.
- **Internal Working**: Realized simply as a combinational comparator: $out = \text{max}(0, in)$. Because the design is INT8, this effectively maps all negative sign-bit (MSB) states to zero.

### D) `fc_layer.v` (Fully Connected Layer FSM)
- **Purpose**: Abstract processing sequence wrapper governing inputs, weights, computing over the MAC, integrating biases, requantizing, and caching to an abstracted output buffer.
- **Internal Working**: Uses a Multi-Cycle Finite State Machine (FSM):
  - `IDLE`: Waits for start signal, presets initial addresses.
  - `COMPUTE`: Loops `IN_FEATURES` times. Generates read addresses and governs the 1-cycle pipeline enabling the `mac_engine`.
  - `REQUANT`: Stalls the pipeline, grabs final accumulator values, adds bias, executes scaling + shifting.
  - `STORE`: Asserts `out_we` to sync the completed neuron evaluation into subsequent memory.
  - `NEXT`: Evaluates if all `OUT_FEATURES` are satisfied; otherwise resets accumulators and advances exactly functionally.

### E) `mnist_inference.v` (Top-Level Controller)
- **Purpose**: Instantiates dual fully-connected components, provisions internal connectivity buffering (1-cycle BRAM replicas), and oversees sequential execution.
- **Internal Working**: Master FSM triggers `fc1_start`, waits for `fc1_done`, transfers execution to `fc2_start`, subsequently raising general `done` upon completion. Integrates memory registers corresponding to standardized DSP block memories.

---

## 3. Python Integration Explanation

To utilize this with a real model, Python exports are mandated:

### 1. Generating Quantized Weights/Biases (`.mem`)
From PyTorch, a generic workflow utilizes `torch.ao.quantization`. 
```python
# Assuming 'model' is quantized natively
fc1_w = model.fc1.weight().int_repr().numpy()
fc1_b = model.fc1.bias().int_repr().numpy() # Sometimes bias isn't explicitly natively 8-bit

# Export format (hex representation for $readmemh)
with open("fc1_weight.mem", "w") as f:
    for val in fc1_w.flatten():
        f.write(f"{val & 0xFF:02x}\n") # Complement formatting

# For 32-bit signed biases
with open("fc1_bias.mem", "w") as f:
    for val in fc1_b.flatten():
        f.write(f"{val & 0xFFFFFFFF:08x}\n")
```

### 2. Generating Input Samples
Takes a standard 28x28 normalized MNIST image, scales it logically, converts to ints.
```python
img_q = np.clip(np.round(img * scale + zero_point), -128, 127).astype(np.int8)
np.savetxt('input.txt', img_q.flatten(), fmt='%d')
```

### 3. Requantization Scale Constants
The `MULTIPLIER` and `SHIFT` parameters natively parallel $S_w \times S_x / S_y$. Python constructs them utilizing techniques tracking $M$ fractions explicitly as an equivalent $\frac{\text{multiplier}}{2^{\text{shift}}}$. Those values must directly substitute parameters identically in instantiate code (`mnist_inference.v`).

---

## 4. Verification Methodology 

**1. Layer-By-Layer Unit Testing (PyTorch VS Verilog vs RTL):**
Each module explicitly matches functional implementations of mathematically identical paradigms. I highly advise generating standard random PyTorch input matrices initially validating output responses layer-by-layer matching bit-exact outputs.

**2. Tolerance Analysis:**
Given quantized logic utilizing exact INT integer constraints universally (no floating point deviations), the numerical difference between PyTorch `int_repr` and this Verilog should empirically be **strictly 0**. Mismatches intrinsically guarantee an implementation discrepancy, generally tied strictly to rounding behaviors (Python's round-half-to-even against RTL shifts dropping LSBs identically). Thus, a tolerance margin of structurally $\pm 1$ per operation occurs solely due to asymmetric rounding shifts but normally zero deviations are expected.

**3. Debugging Toolchain:**
When the final `result_logits` array fails to reconcile PyTorch expected behavior, output the `mac_acc` prior to Requantization explicitly to standard out sequentially validating against Python's accumulation functions (`np.dot(W, X) + B`). 

---

## 5. Next Improvements and Known Limitations
- **Limitations:**
  - This architecture executes operations sequentially neuron-by-neuron allocating a single MAC engine per layer. It takes ~100k cycles per image.
  - Memory scales linearly; integrating physical hardware will necessitate parameterizing RAM blocks utilizing native FPGA IP arrays via mapping tools (Vivado/Quartus). 

- **Improvements:**
  - **Vectorization**: Instead of sequentially retrieving scalar instances, retrieving e.g., 4 parameters simultaneously leveraging a SIMD instruction processing utilizing 4 MAC engines significantly elevates compute density functionally parsing bandwidth overhead natively. 
  - **Pipelining Layers**: Layer 1 functionally holds operation over Layer 2. By isolating their physical RAM dependencies as decoupled ping-pong buffers, the design efficiently supports streamlined inference throughput concurrently resolving image classification cascades dynamically.
