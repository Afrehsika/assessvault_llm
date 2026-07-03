# Local LLM Inference with Qwen2.5-Math-1.5B

This repository contains scripts to seamlessly download and run the highly capable **Qwen2.5-Math-1.5B** mathematical reasoning model entirely locally on your CPU.

## Prerequisites

Before running any scripts, ensure you have the necessary Python libraries installed in your specific Python environment:

```bash
pip install transformers torch accelerate psutil huggingface_hub
```

## Step 1: Download the Model

Run the `download_model.py` script. 

This script connects directly to Hugging Face and downloads the raw model weights (~3GB) into a new local folder called `Qwen2.5-Math-1.5B-local`. This ensures all files are present physically on your machine for offline use.

```bash
python download_model.py
```

## Step 2: Run Inference & Benchmarks

Once the model is downloaded, you can ask the model complex mathematical and scientific questions using the `inference_qwen.py` script.

```bash
python inference_qwen.py
```

### Advanced CPU Optimizations Included
The inference script is heavily optimized for CPU execution without requiring complex C++ build tools:
1. **Intel MKL Optimization:** Dynamically maps physical CPU cores (bypassing inefficient hyperthreading) to PyTorch's Intel Math Kernel Library (MKL) thread configuration for maximum matrix multiplication efficiency.
2. **Bfloat16 Precision:** Uses native `bfloat16` precision to maintain mathematical accuracy while drastically reducing the CPU memory bandwidth bottlenecks typically seen with `float32`.

### Dynamic Hardware Benchmarking
After generating the answer, the script uses `psutil` to dynamically inspect your actual processor architecture (cores, clock speed, instructions). It will print out a comprehensive benchmark showing:
* Generation Speed (Tokens/second)
* The Model's Achieved GFLOPS
* Your CPU's Theoretical Peak GFLOPS
* Overall Hardware Utilization %
