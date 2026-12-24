import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_rand_like_logical_and_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    sig = tl.sigmoid(x)
    # Deterministic per-element pseudo-random value in [0, 1) derived from the
    # element index via a 64-bit integer hash (split into 32-bit constants to
    # stay within the builder's integer range), standing in for torch.rand_like(x).
    h = (offs.to(tl.int64) + 1) * 2654435761
    h = (h ^ (h >> 30)) * 11400714819323198485
    h = (h ^ (h >> 27)) * 11400714819323198485
    h = h ^ (h >> 31)
    r = (h & 4294967295).to(tl.float32) * (1.0 / 4294967296.0)
    result = (sig > 0) & (r > 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sigmoid_rand_like_logical_and_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
