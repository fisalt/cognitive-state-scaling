from huggingface_hub import snapshot_download


print(
    snapshot_download(
        "Qwen/Qwen3.5-4B-Base",
        local_dir="/home/wangning/rsa2_qwen3/Qwen3.5-4B-Base",
    ),
    flush=True,
)
