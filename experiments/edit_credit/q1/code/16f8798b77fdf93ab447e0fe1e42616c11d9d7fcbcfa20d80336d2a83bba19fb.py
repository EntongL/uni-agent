import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x shape: (batch, 3, 64, 64), other shape: (1, 64, 64)
    # out shape: (batch, 1, 64, 64)
    # Each program handles one batch element's (64,64) output
    batch_idx = tl.program_id(0)
    # Load the 3 slices of shape (64,64) for this batch element and compute product
    # x offset for batch: batch_idx * 3 * 64 * 64
    base = batch_idx * 3 * 64 * 64
    # Compute product over dim=1 (the 3 slices)
    # Load all 3 slices as (64, 64)
    offs_m = tl.arange(0, 64)
    offs_n = tl.arange(0, 64)
    indices = offs_m[:, None] * 64 + offs_n[None, :]
    # Load 3 slices
    slice0 = tl.load(x_ptr + base + indices)
    slice1 = tl.load(x_ptr + base + 64 * 64 + indices)
    slice2 = tl.load(x_ptr + base + 2 * 64 * 64 + indices)
    prod = slice0 * slice1 * slice2
    # Convert to int64, XOR with other, convert back to float32
    prod_int = prod.to(tl.int64)
    other_val = tl.load(other_ptr + indices).to(tl.int64)
    result = tl.bitwise_xor(prod_int, other_val).to(tl.float32)
    # Store to out: shape (batch, 1, 64, 64), so offset is batch_idx * 64 * 64
    tl.store(out_ptr + batch_idx * 64 * 64 + indices, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, 64, 64), device=x.device, dtype=torch.float32)
        _prod_xor_kernel[(x.shape[0],)](x, self.other, out, 64 * 64, BLOCK=64)
        return out
