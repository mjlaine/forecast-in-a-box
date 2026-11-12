"""Exercise the container's Torch and Flash Attention GPU implementations."""

import torch
from flash_attn import flash_attn_func

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable inside the Spark container; check the host driver and Docker GPU access"
    )
q = torch.randn(1, 32, 2, 64, device="cuda", dtype=torch.float16)
flash_attn_func(q, q, q)
torch.cuda.synchronize()
print("GPU:", torch.cuda.get_device_name(0), "Torch:", torch.__version__)
