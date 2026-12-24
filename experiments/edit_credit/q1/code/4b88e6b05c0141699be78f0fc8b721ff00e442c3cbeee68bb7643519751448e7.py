import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_rand_like_logical_and_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    sig = tl.sigmoid(x)
    # Generate pseudo-random values in [0, 1) using a hash-based PRNG
    # Use a simple xorshift-like hash on the index
    h = offs.to(tl.int64)
    h = (h ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    h = (h * 0xC2B2AE3D27D4EB4F) & 0xFFFFFFFFFFFFFFFF
    h = (h ^ (h >> 31)) & 0xFFFFFFFFFFFFFFFF
    # Convert to float in [0, 1)
    rand_val = (h & 0x000000007FFFFFFF).to(tl.float32) / 9223372036854775808.0
    result = (sig != 0) & (rand_val != 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_rand_like_logical_and_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
