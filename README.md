# PGC-05 — Neural Network Layers in CUDA

**Parallel and GPU Computing Laboratory · Experiment 5**

This project implements the forward pass of a small two-layer neural network using custom CUDA C++ kernels. The same computation is performed on the CPU and GPU so that the results can be checked for correctness and their execution times can be compared.

> **Note:** This experiment demonstrates forward propagation (inference) only. It does not train the network and does not include backpropagation, loss calculation, or an optimizer.

---

## 1. Aim

To implement and evaluate three basic neural-network operations using CUDA:

- Matrix multiplication with bias addition
- ReLU activation
- Sigmoid activation

The experiment also compares the CPU and GPU implementations, checks whether their outputs match within an accepted tolerance, and measures execution time.

## 2. Experiment Overview

The program uses a two-layer feed-forward neural network. The operations take place in this order:

**Input → First matrix multiplication and bias addition → ReLU → Second matrix multiplication and bias addition → Sigmoid → Output**

The CPU version calculates the same operations using standard C++ loops. The GPU version uses CUDA kernels to perform the calculations on the NVIDIA GPU.

### Network configuration

| Item | Size |
|---|---:|
| Number of input samples (batch size) | 256 |
| Input features per sample | 128 |
| Neurons in the hidden layer | 64 |
| Output values per sample | 10 |
| Repeated timing runs | 20 |

### Data dimensions

| Data | Dimensions |
|---|---:|
| Input data | 256 × 128 |
| First-layer weights | 128 × 64 |
| First-layer bias | 64 values |
| Hidden-layer output | 256 × 64 |
| Second-layer weights | 64 × 10 |
| Second-layer bias | 10 values |
| Final output | 256 × 10 |

The input values and weights are generated using fixed sine and cosine calculations. This ensures that the CPU and GPU use the same data when their results are compared.

## 3. Operations Implemented

### Matrix multiplication with bias

The program multiplies two matrices and adds a bias value to each output column. In the CUDA implementation, each thread calculates one output element. Boundary checks prevent threads from accessing positions outside the output matrix.

### ReLU activation

ReLU replaces negative values with zero and leaves zero or positive values unchanged.

### Sigmoid activation

Sigmoid converts each input into a value between zero and one. It is applied to the output of the second layer.

### CPU and GPU execution

- **CPU:** Performs the matrix and activation operations using standard C++ functions and loops.
- **GPU:** Copies the input data, weights, and biases to device memory, launches the CUDA kernels in sequence, and copies the final output back to the CPU.
- **Validation:** Compares the CPU and GPU output values and reports the maximum absolute difference.

## 4. Repository Contents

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

| File | Description |
|---|---|
| `neural_network.cu` | Contains the CUDA kernels, CPU reference functions, kernel tests, forward-pass implementation, and timing code. |
| `01_gpu_and_cuda_setup.jpg` | Shows GPU and CUDA Toolkit verification. |
| `02_cuda_kernel_test.png` | Shows a basic CUDA memory-allocation and kernel-launch check. |
| `03_neural_network_output.jpg` | Shows the neural-network program's compilation and execution output. |
| `04_execution_time_graph.png` | Compares CPU, GPU kernel-only, and GPU end-to-end execution times. |
| `05_speedup_graph.png` | Compares kernel-only and end-to-end GPU speedups. |

## 5. Hardware and Software Requirements

### Hardware
- NVIDIA CUDA-capable GPU
- Windows 10/11, 64-bit computer

### Software
- NVIDIA GPU driver compatible with the CUDA Toolkit
- NVIDIA CUDA Toolkit, including `nvcc`
- Visual Studio 2022 Build Tools
- Desktop development with C++ workload
- MSVC v143 x64/x86 build tools
- Windows 10/11 SDK

The lab manual's demonstrated workstation uses an NVIDIA RTX 4500 Ada Generation GPU and CUDA Toolkit 13.0. Your GPU model, driver, Toolkit version, and timing results may differ.

## 6. Setup, Compilation and Execution

Run the commands below from the **Developer Command Prompt for VS 2022** or **x64 Native Tools Command Prompt for VS 2022**. Do not use an ordinary PowerShell window for compilation because `nvcc` also needs Microsoft's `cl.exe` compiler.

### Step 1 — Check the NVIDIA GPU and driver

```bat
nvidia-smi
```

Confirm that an NVIDIA GPU appears in the output.

### Step 2 — Check the CUDA compiler

```bat
nvcc --version
where.exe nvcc
```

These commands check that the CUDA compiler is installed and available.

### Step 3 — Check the Microsoft C++ compiler

Open the Visual Studio Developer Command Prompt and run:

```bat
where cl
cl
```

A path to `cl.exe` and the compiler information should appear.

### Step 4 — Open the project folder

Navigate to the folder that contains `neural_network.cu`. For example:

```bat
cd /d "C:\path\to\PGC-05-Neural-Network-Layers-in-CUDA"
```

Replace the example path with the actual location of your project. Keep the project in a user-writable folder, such as Documents, rather than `C:\Windows\System32`.

### Step 5 — Compile the CUDA program

```bat
nvcc -O2 neural_network.cu -o neural_network.exe
```

For a GPU with a known compute capability, an architecture option can be added. The reference RTX 4500 Ada system uses `sm_89`:

```bat
nvcc -O2 -arch=sm_89 neural_network.cu -o neural_network.exe
```

Use `-arch=sm_89` only if it is appropriate for the GPU being used. Otherwise, use the general command or the architecture value supported by your GPU and CUDA Toolkit.

### Step 6 — Run the program

```bat
neural_network.exe
```

A successful run should display the GPU name, three passing kernel tests, the network dimensions, CPU and GPU timings, the maximum output difference, and the CPU/GPU matching result.

## 7. Setup and Execution Screenshots

### GPU and CUDA Toolkit verification

This screenshot records the NVIDIA GPU and CUDA compiler environment used for the reference setup.

![GPU and CUDA setup](screenshots/01_gpu_and_cuda_setup.jpg)

### Basic CUDA kernel test

This screenshot shows a separate basic CUDA check, including device detection, memory allocation, and a sample kernel result.

![CUDA kernel test](screenshots/02_cuda_kernel_test.png)

### Neural-network program output

This screenshot shows the neural-network program's kernel validation, dimensions, execution times, speedups, and CPU/GPU output comparison.

![Neural network execution output](screenshots/03_neural_network_output.jpg)

## 8. Performance Measurement

The program reports three average execution times:

- **CPU compute time:** Time taken by the CPU to perform the complete forward pass, averaged over 20 runs.
- **GPU kernel-only time:** Time taken by the GPU kernels when the input data and weights are already stored in GPU memory.
- **GPU end-to-end time:** Time for transferring the input data, weights, and biases to the GPU, running the kernels, synchronizing, and copying the output back to the CPU.

The GPU performs a warm-up run before timing. This helps reduce the effect of one-time initialization overhead on the measurements.

### Understanding the speedup

Speedup is calculated by dividing the CPU execution time by the corresponding GPU execution time.

- **Kernel-only speedup:** CPU average time divided by GPU kernel-only average time.
- **End-to-end speedup:** CPU average time divided by GPU end-to-end average time.

A speedup greater than 1 means that the GPU execution was faster for that measurement. The end-to-end time includes data transfers and synchronization, so it is usually higher than the kernel-only time.

## 9. Reference Performance Results

The following values are taken from the performance screenshots supplied with the reference repository. They are included to explain the graphs and are **not measurements from every computer**.

| Run | CPU average (ms) | GPU kernel-only (ms) | GPU end-to-end (ms) | Kernel-only speedup | End-to-end speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.717745 | 0.021043 | 0.091440 | 34.11× | 7.85× |
| 2 | 0.728520 | 0.031587 | 0.077320 | 23.06× | 9.42× |
| 3 | 0.720060 | 0.021248 | 0.084235 | 33.89× | 8.55× |
| 4 | 0.719140 | 0.043459 | 0.180730 | 16.55× | 3.98× |

### Execution-time comparison

The graph compares the average CPU time with the GPU kernel-only and GPU end-to-end times across the four reference runs.

![Execution time comparison](screenshots/04_execution_time_graph.png)

### GPU speedup comparison

This graph compares the speedup achieved by the GPU kernels alone with the speedup achieved when data transfers and synchronization are included.

![GPU speedup comparison](screenshots/05_speedup_graph.png)

### Result interpretation

- In the supplied reference runs, GPU kernel-only execution takes less time than the CPU forward pass.
- GPU end-to-end time is higher than kernel-only time because it includes data transfers and synchronization.
- The measured speedup changes between runs. Hardware, system load, driver, compiler, and timing variation can affect the results.
- The reference run's maximum output difference is reported as `0.000000`, and the CPU and GPU outputs match within the program's tolerance.

## 10. Correctness Checks

Before the complete forward pass is timed, the program checks the three CUDA operations using small test inputs with known results.

| Test | Input | Expected result |
|---|---|---|
| Matrix multiplication with bias | Two small matrices and bias values `[1, -1]` | `[[23, 27], [50, 63]]` |
| ReLU | `[-2, 0, 3, -4, 5]` | `[0, 0, 3, 0, 5]` |
| Sigmoid | `[-2, 0, 2]` | Approximately `[0.119203, 0.5, 0.880797]` |

For the complete network, the program compares each CPU output value with the corresponding GPU output value. It reports the largest absolute difference between the two sets of results.

The program considers the outputs a match when this difference is less than `0.0001`.

A successful execution should report:

- Matrix multiplication with bias: **PASSED**
- ReLU: **PASSED**
- Sigmoid: **PASSED**
- Maximum absolute output difference: less than **0.0001**
- CPU and GPU outputs: **MATCH (within tolerance)**

## 11. Troubleshooting

| Problem | Suggested action |
|---|---|
| `nvcc` is not recognized | Check the CUDA Toolkit installation and the system `PATH`. Run `where.exe nvcc`. |
| `nvcc` cannot find `cl.exe` | Open the Visual Studio 2022 Developer Command Prompt and run `where cl`. Check that the C++ workload and MSVC v143 tools are installed. |
| The executable cannot be created | Close any running copy of the program and compile from a user-writable folder. Avoid `C:\Windows\System32`. |
| No CUDA device is detected | Check `nvidia-smi`, the NVIDIA driver, and whether the computer has an available CUDA-capable GPU. |
| A kernel test fails | Check the CUDA error message, matrix dimensions, memory allocation, indexing, and data-copy operations. |
| CPU and GPU outputs do not match | Check the order of the forward-pass operations, matrix dimensions, bias indexing, kernel launch dimensions, and memory copies. |
| Execution times vary | Repeat the program and record the hardware and software configuration. Avoid heavy background workloads during measurement. |

## 12. Conclusion

In this experiment, matrix multiplication with bias, ReLU, and sigmoid were implemented using custom CUDA kernels. These operations were combined to perform a two-layer neural-network forward pass on the GPU. The same computation was performed on the CPU, and both outputs were compared to check numerical correctness. CPU execution time, GPU kernel-only time, and GPU end-to-end time were measured to study the effect of GPU computation and data-transfer overhead. The supplied reference results show successful kernel tests and matching CPU and GPU outputs; actual performance values should be recorded from the system used to run the experiment.
