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
    # element index via a 32-bit integer hash (all constants < 2**32), standing
    # in for torch.rand_like(x).
    h = (offs.to(tl.int32) + 1) * 1664525
    h = (h ^ (h >> 13)) * 2246822507
    h = h ^ (h >> 16)
    r = (h & 2147483647).to(tl.float32) * (1.0 / 2147483648.0)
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
