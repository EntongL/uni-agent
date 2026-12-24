import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_eq_kernel(x_ptr, out_ptr, N, threshold, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    sig = 1.0 / (1.0 + tl.exp(-x))
    silu = x * sig
    eq_mask = (x == threshold).to(silu.dtype)
    y = silu * eq_mask
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _silu_eq_kernel[grid](x_flat, out, N, self.threshold, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
