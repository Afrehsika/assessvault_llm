import os
from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen2.5-Math-1.5B"
local_dir = "./Qwen2.5-Math-1.5B-local"

print(f"Downloading {model_id} directly to your PC...")
print(f"It will be saved in: {os.path.abspath(local_dir)}")

# This downloads all the model files to the specific folder
snapshot_download(
    repo_id=model_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False # Forces actual files instead of shortcuts
)

print("\nDownload complete! The model is now saved locally on your PC.")
