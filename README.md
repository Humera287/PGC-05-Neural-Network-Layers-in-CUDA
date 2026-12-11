# PGC-05 — Neural Network Layers in CUDA

**Parallel and GPU Computing Laboratory · Experiment 5**

This repository implements a small two-layer feed-forward neural-network **forward pass** using custom CUDA C++ kernels. It compares the same computation on the CPU and GPU, checks numerical correctness, and measures GPU execution time in two ways: kernel-only and end-to-end.

> **Scope:** This experiment performs inference (forward propagation) only. It does not train a neural network and does not implement backpropagation, loss calculation, or an optimizer.

---

## 1. Aim

To implement and evaluate the following neural-network operations with custom CUDA kernels:

1. Matrix multiplication with bias addition.
2. ReLU activation.
3. Sigmoid activation.
4. A complete two-layer forward pass on the CPU and GPU.
5. Numerical validation and CPU/GPU performance comparison.

## 2. Learning Outcomes

After completing the experiment, you should be able to:

- Explain CUDA kernels, threads, blocks, and grid dimensions.
- Implement matrix multiplication with bias using a CUDA kernel.
- Implement element-wise ReLU and sigmoid activation kernels.
- Allocate device memory and transfer data between host and device.
- Compare GPU output with a CPU reference implementation.
- Measure execution time and calculate kernel-only and end-to-end speedup.

## 3. Neural Network Model

The program performs the following forward pass:

\[
Z_1 = XW_1 + b_1, \qquad A_1 = \operatorname{ReLU}(Z_1)
\]
\[
Z_2 = A_1W_2 + b_2, \qquad Y = \operatorname{Sigmoid}(Z_2)
\]

The operations are executed in this order:

**Input → Linear layer + bias → ReLU → Linear layer + bias → Sigmoid → Output**

### Tensor dimensions

| Tensor / parameter | Shape / value | Description |
|---|---:|---|
| Input `X` | `256 × 128` | 256 input samples, 128 features each |
| Weight `W1` | `128 × 64` | First layer weights |
| Bias `b1` | `64` | First layer bias |
| Hidden activation `A1` | `256 × 64` | Output after first linear layer and ReLU |
| Weight `W2` | `64 × 10` | Second layer weights |
| Bias `b2` | `10` | Second layer bias |
| Final output `Y` | `256 × 10` | Sigmoid output |
| Benchmark repetitions | `20` | Repeated executions used for average timings |

The input values and weights are generated deterministically using sine and cosine expressions. This gives the CPU and GPU identical input data for comparison.

## 4. CUDA Kernels and CPU Reference

### 4.1 Matrix multiplication with bias

For matrices `A` (`M × K`) and `B` (`K × N`), each output element is:

\[
C[row,col] = \sum_{k=0}^{K-1} A[row,k]B[k,col] + bias[col]
\]

The CUDA implementation assigns an output coordinate to each thread. A two-dimensional block is used for the matrix operation, with bounds checks to prevent threads outside the output matrix from accessing memory.

### 4.2 ReLU activation

\[
\operatorname{ReLU}(x)=\max(0,x)
\]

Negative values become zero; non-negative values remain unchanged.

### 4.3 Sigmoid activation

\[
\operatorname{Sigmoid}(x)=\frac{1}{1+e^{-x}}
\]

The sigmoid function maps each input to a value between zero and one.

### 4.4 CPU and GPU paths

- **CPU path:** uses ordinary C++ loops and functions as the reference implementation.
- **GPU path:** allocates device buffers, copies inputs/weights/biases to the GPU, launches the CUDA kernels in forward-pass order, and copies the final output back.
- **Validation:** compares every CPU and GPU output element and reports the maximum absolute difference.

## 5. Repository Contents

```text
PGC-05-Neural-Network-Layers-in-CUDA/
├── README.md
├── neural_network.cu
├── .gitignore
└── screenshots/
    ├── 01_gpu_and_cuda_setup.jpg
    ├── 02_cuda_kernel_test.png
    ├── 03_neural_network_output.jpg
    ├── 04_execution_time_graph.png
    └── 05_speedup_graph.png
```

| File | Purpose |
|---|---|
| `neural_network.cu` | CUDA kernels, CPU reference functions, kernel tests, forward pass, and timing code |
| `01_gpu_and_cuda_setup.jpg` | GPU and CUDA Toolkit verification screenshot |
| `02_cuda_kernel_test.png` | Separate CUDA allocation and kernel-launch check |
| `03_neural_network_output.jpg` | Compilation and completed program output |
| `04_execution_time_graph.png` | CPU, GPU kernel-only, and GPU end-to-end timing comparison |
| `05_speedup_graph.png` | Kernel-only and end-to-end speedup comparison |

## 6. Software and Hardware Requirements

### Hardware

- NVIDIA CUDA-capable GPU.
- Windows 10/11 64-bit computer with sufficient memory.

### Software

- NVIDIA GPU driver compatible with the installed CUDA Toolkit.
- NVIDIA CUDA Toolkit (`nvcc`).
- Visual Studio 2022 Build Tools.
- **Desktop development with C++** workload.
- MSVC v143 x64/x86 build tools and Windows 10/11 SDK.

The supplied reference screenshots show an **NVIDIA RTX 4500 Ada Generation** GPU and CUDA Toolkit **13.4**. The lab manual's demonstrated environment may show a different Toolkit release (for example, 13.0). Use the versions installed on the machine where you run the experiment; timing values will vary by hardware, driver, compiler, and system load.

## 7. Setup and Build Instructions (Windows)

### Step 1 — Verify the GPU driver

Open PowerShell and run:

```powershell
nvidia-smi
```

Confirm that an NVIDIA GPU is listed.

### Step 2 — Verify the CUDA compiler

```powershell
nvcc --version
where.exe nvcc
```

Confirm that `nvcc` is installed and available through `PATH`.

### Step 3 — Open the correct compiler prompt

Open **Developer Command Prompt for VS 2022** or **x64 Native Tools Command Prompt for VS 2022**. Check that the Microsoft C++ compiler is available:

```bat
where cl
cl
```

The `cl.exe` check must be done in the Visual Studio Developer Command Prompt, not an ordinary PowerShell window. The setup screenshot in this repository shows `where cl` being attempted in PowerShell; its failure there is not evidence that the Visual Studio compiler is missing.

### Step 4 — Navigate to the repository

In the Developer Command Prompt, change to the folder containing `neural_network.cu`:

```bat
cd /d "C:\path\to\PGC-05-Neural-Network-Layers-in-CUDA"
```

Replace the example path with the actual folder location. Work in a user-writable folder such as Documents, not `C:\Windows\System32`.

### Step 5 — Compile

Portable command from the lab procedure:

```bat
nvcc -O2 neural_network.cu -o neural_network.exe
```

For the RTX 4500 Ada reference system shown in the screenshots, the build was run with:

```bat
nvcc -O2 -arch=sm_89 neural_network.cu -o neural_network.exe
```

Use `-arch=sm_XX` only when you know the compute capability of your GPU. The `sm_89` setting is specific to the Ada reference GPU and should not be copied blindly to a different GPU.

### Step 6 — Run

```bat
neural_network.exe
```

The program should report all three kernel tests as `PASSED`, print the tensor dimensions and timings, and finish with CPU/GPU outputs matching within tolerance.

## 8. Screenshots: Setup and Execution

### 8.1 GPU and CUDA Toolkit verification

The screenshot records the reference system's NVIDIA GPU, driver information, CUDA compiler version, and compiler paths. Note that `where cl` was attempted from PowerShell in this capture; use the Visual Studio Developer Command Prompt for the actual `cl.exe` verification described above.

![GPU and CUDA setup](screenshots/01_gpu_and_cuda_setup.jpg)

### 8.2 Basic CUDA memory and kernel-launch test

This separate check reports one CUDA device, successful GPU memory allocation, a successful kernel launch, and the sample result `100 200 300`.

![CUDA kernel test](screenshots/02_cuda_kernel_test.png)

### 8.3 Neural-network program output

The reference run shows the matrix multiplication + bias, ReLU, and sigmoid tests passing. It also reports the input/hidden/output dimensions, timing measurements, maximum output difference, and CPU/GPU match.

![Neural network program output](screenshots/03_neural_network_output.jpg)

## 9. Timing Methodology

The program reports three average execution times:

- **CPU compute time:** average time for the CPU forward pass over 20 repetitions.
- **GPU kernel-only time:** measured with CUDA events while the input data and weights are already on the GPU. It measures the GPU kernel execution path without including the host-to-device setup copies for each measured run.
- **GPU end-to-end time:** measured with a host clock. It includes copying inputs, weights, and biases to the GPU, running the forward pass, synchronizing, and copying the output back to the CPU.

The GPU is warmed up before timing to reduce one-time initialization effects. Kernel-only and end-to-end measurements have different scopes and should not be treated as interchangeable.

### Speedup formulae

\[
\text{Kernel-only speedup} = \frac{\text{CPU average time}}{\text{GPU kernel-only average time}}
\]

\[
\text{End-to-end speedup} = \frac{\text{CPU average time}}{\text{GPU end-to-end average time}}
\]

A speedup greater than `1×` means the measured GPU path is faster than the CPU path for that timing scope. End-to-end speedup is normally lower because it includes data-transfer and synchronization overhead.

## 10. Reference Performance Results

The following measurements are transcribed from the **supplied reference repository's screenshots and graph data**. They are included to explain the graphs, not to claim that these timings were measured on every machine. Record your own output when performing the experiment and replace or supplement this table with your measurements.

| Reference run | CPU average (ms) | GPU kernel-only (ms) | GPU end-to-end (ms) | Kernel-only speedup | End-to-end speedup | Maximum difference |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.717745 | 0.021043 | 0.091440 | 34.11× | 7.85× | 0.000000 |
| 2 | 0.728520 | 0.031587 | 0.077320 | 23.06× | 9.42× | 0.000000 |
| 3 | 0.720060 | 0.021248 | 0.084235 | 33.89× | 8.55× | 0.000000 |
| 4 | 0.719140 | 0.043459 | 0.180730 | 16.55× | 3.98× | 0.000000 |

### Execution-time comparison

The graph compares the CPU time with the GPU kernel-only and GPU end-to-end times across four reference runs.

![Execution time comparison across four reference runs](screenshots/04_execution_time_graph.png)

### GPU speedup comparison

This graph shows that kernel-only speedup is higher than end-to-end speedup in each reference run because end-to-end timing includes data transfers and synchronization.

![GPU speedup comparison across four reference runs](screenshots/05_speedup_graph.png)

### Interpretation

- The GPU kernel-only measurements are lower than the CPU compute measurements in all four supplied reference runs.
- End-to-end time is higher than kernel-only time because it includes data movement and synchronization.
- The speedup varies from run to run, showing why timing should be repeated and interpreted in the context of the system configuration.
- The maximum absolute output difference is `0.000000` in the supplied reference results, and the program reports that CPU and GPU outputs match within tolerance.

## 11. Correctness Checks and Expected Behaviour

The program first runs three small known-answer tests:

| Test | Input | Expected result |
|---|---|---|
| Matrix multiplication + bias | `A = [[1,2,3],[4,5,6]]`, `B = [[1,2],[3,4],[5,6]]`, `bias = [1,-1]` | `[[23,27],[50,63]]` |
| ReLU | `[-2,0,3,-4,5]` | `[0,0,3,0,5]` |
| Sigmoid | `[-2,0,2]` | Approximately `[0.119203,0.5,0.880797]` |

For the full forward pass, the program calculates:

\[
\text{Maximum absolute difference} = \max_i |CPU_i-GPU_i|
\]

The output is considered a match when the maximum difference is less than `1e-4`.

A successful run should show:

- Matrix multiplication + bias: `PASSED`
- ReLU: `PASSED`
- Sigmoid: `PASSED`
- Maximum absolute output difference below `0.0001`
- CPU and GPU outputs: `MATCH (within tolerance)`

## 12. Observation Table — Fill with Your Own Run

Do not submit the reference timings as if they were measured on your computer. Copy the values printed by your own execution into the **Observed value** column.

| Measurement | Your observed value | Unit |
|---|---:|---|
| GPU model |  | — |
| CUDA Toolkit version |  | — |
| CPU average compute time |  | ms |
| GPU kernel-only time |  | ms |
| GPU end-to-end time |  | ms |
| Kernel-only speedup |  | × |
| End-to-end speedup |  | × |
| Maximum absolute output difference |  | — |
| Matrix multiplication + bias test |  | PASS/FAIL |
| ReLU test |  | PASS/FAIL |
| Sigmoid test |  | PASS/FAIL |
| CPU/GPU output validation |  | MATCH/NO MATCH |

## 13. Troubleshooting

| Problem | Suggested check / solution |
|---|---|
| `nvcc` is not recognized | Check CUDA Toolkit installation and `PATH`; run `where.exe nvcc`. |
| `nvcc fatal: Cannot find compiler 'cl.exe' in PATH` | Use the VS 2022 x64 Developer Command Prompt and verify with `where cl`. Install the C++ workload and MSVC v143 tools if needed. |
| Linker cannot create `neural_network.exe` | Close any running copy and compile from a user-writable folder, not `C:\Windows\System32`. |
| No CUDA device detected | Check `nvidia-smi`, the GPU driver, CUDA compatibility, and whether the machine exposes a CUDA-capable NVIDIA GPU. |
| A kernel test fails | Check the CUDA error, input dimensions, indexing, allocation sizes, and memory-copy directions. |
| CPU/GPU outputs do not match | Check the forward-pass order, matrix dimensions, bias indexing, kernel launch dimensions, and host/device copies. |
| Timings vary between runs | Repeat the benchmark, avoid heavy background workloads, and record the GPU model, driver, Toolkit, and compiler settings. |

## 14. Precautions

1. Use a CUDA-capable NVIDIA GPU with a compatible driver and CUDA Toolkit.
2. Compile from the Visual Studio x64 Developer Command Prompt so `cl.exe` is available to `nvcc`.
3. Keep the project in a user-writable directory.
4. Preserve the `.cu` extension of the source file.
5. If tensor dimensions are changed, update memory allocations, kernel launch dimensions, and CPU/GPU calculations consistently.
6. Verify kernel tests and CPU/GPU output matching before interpreting performance results.
7. Repeat timing runs and record the actual system configuration.

## 15. Viva-Voce Preparation

1. What is a CUDA kernel?
2. What is the difference between host memory and device memory?
3. What do `blockIdx`, `blockDim`, and `threadIdx` represent?
4. Why is a boundary check required in a CUDA kernel?
5. What is matrix multiplication with bias?
6. Define ReLU and sigmoid activation functions.
7. What is a neural-network forward pass?
8. Does this experiment train the neural network?
9. Why are CUDA events used for kernel timing?
10. What is the difference between kernel-only and end-to-end timing?
11. Why can data-transfer overhead reduce GPU speedup?
12. How is maximum absolute output difference calculated?
13. Why might CPU and GPU floating-point results differ slightly?
14. What does a speedup of `19.87×` mean?
15. Why is the GPU warmed up before timing?

## 16. Conclusion

This experiment implements a two-layer neural-network forward pass using custom CUDA kernels for matrix multiplication with bias, ReLU, and sigmoid. A CPU implementation provides a reference result for numerical validation. The program measures CPU compute time, GPU kernel-only time, and GPU end-to-end time, allowing the effects of data-transfer overhead to be observed. In the supplied reference run, all three kernel tests passed and the CPU and GPU outputs matched within the specified tolerance. Actual timing and speedup values should be recorded from the system used for the experiment.
