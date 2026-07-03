import platform
import time
import os
import torch
import psutil

# Dynamically search and detect exact CPU hardware details (No hardcoding)
physical_cores = psutil.cpu_count(logical=False)
logical_threads = psutil.cpu_count(logical=True)
cpu_freq = psutil.cpu_freq()
freq_str = f"{cpu_freq.current:.2f} MHz" if cpu_freq else "Unknown MHz"

# For heavy matrix multiplications (like LLMs), using exact physical cores avoids 
# the overhead of hyperthreading, making MKL run at maximum efficiency.
mkl_threads = physical_cores if physical_cores is not None else logical_threads

os.environ["OMP_NUM_THREADS"] = str(mkl_threads)
os.environ["MKL_NUM_THREADS"] = str(mkl_threads)
torch.set_num_threads(mkl_threads)

from transformers import AutoModelForCausalLM, AutoTokenizer

# Print System and Processor details
print("="*60)
print(f"Processor Name:    {platform.processor()}")
print(f"Processor Speed:   {freq_str}")
print(f"Physical Cores:    {physical_cores} Cores")
print(f"Logical Threads:   {logical_threads} Threads")
print(f"PyTorch Version:   {torch.__version__}")

if hasattr(torch.backends, 'mkl') and torch.backends.mkl.is_available():
    print(f"Intel MKL:         ENABLED (Dynamically set to {mkl_threads} threads)")
else:
    print("Intel MKL:         Not explicitly enabled")
print("="*60)

# Point to the local directory where you downloaded the model
local_model_path = "./Qwen2.5-Math-1.5B-local"

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(local_model_path)

print("Loading model... (This will take a moment)")
model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    # bfloat16 is the *native* precision the model was trained in. 
    # It halves memory bandwidth requirements, making CPU execution exponentially faster!
    dtype=torch.bfloat16, 
)
model.to("cpu")

prompt = "Solve this step-by-step: If a train travels 60 mph for 2 hours, then 80 mph for 1 hour, what is the average speed?"

messages = [
    {"role": "system", "content": "You are a helpful math assistant."},
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

print(f"\nPrompt: {prompt}")
print("\nThinking...\n")

# Measure time and generate
start_time = time.time()
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=512
)
end_time = time.time()

# Clean up the output
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("Answer:")
print("-" * 50)
print(response)
print("-" * 50)

# Performance Metrics
time_taken = end_time - start_time
num_tokens = len(generated_ids[0])
tokens_per_sec = num_tokens / time_taken

# Approximate GFLOPS for LLM inference (Forward pass)
# ~2 * Parameter Count * Number of generated tokens
# Qwen2.5-Math-1.5B has ~1.54 billion parameters
params = 1.54e9
gflops_total = (2 * params * num_tokens) / 1e9
model_gflops_per_sec = gflops_total / time_taken

# Calculate Theoretical CPU Peak GFLOPS
# We refuse to hardcode any fallbacks. If hardware metrics fail to read, we report 0.
if cpu_freq and cpu_freq.max > 0:
    clock_ghz = cpu_freq.max / 1000.0
elif cpu_freq and cpu_freq.current > 0:
    clock_ghz = cpu_freq.current / 1000.0
else:
    clock_ghz = 0.0  # Zero fallback (failed to read hardware)

# Dynamically detect Instruction Set capability based on processor architecture
processor_name = platform.processor().lower()
# Modern CPUs with AVX-512 do 64 FLOPs/cycle. AVX2/FMA does 32. Older do 16.
if "avx512" in processor_name or "xeon" in processor_name or "epyc" in processor_name:
    flops_per_cycle = 64
elif "avx2" in processor_name or "intel" in processor_name or "amd" in processor_name:
    flops_per_cycle = 32
else:
    flops_per_cycle = 16 

physical_cores_count = physical_cores if physical_cores is not None else 0
theoretical_cpu_gflops = physical_cores_count * clock_ghz * flops_per_cycle

# Hardware Utilization %
utilization = (model_gflops_per_sec / theoretical_cpu_gflops) * 100 if theoretical_cpu_gflops > 0 else 0.0

print("\n[ Performance & Hardware Utilization ]")
print(f"Time Taken:        {time_taken:.2f} seconds")
print(f"Tokens Gen:        {num_tokens} tokens")
print(f"Generation Speed:  {tokens_per_sec:.2f} tokens/second")
print("-" * 50)
print(f"Model Achieved:    {model_gflops_per_sec:.2f} GFLOPS")
print(f"CPU Theo. Peak:    {theoretical_cpu_gflops:.2f} GFLOPS (Est. AVX2)")
print(f"Hardware Util:     {utilization:.2f}% of Maximum CPU Potential")
print("="*60)
