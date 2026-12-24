import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(x_ptr, out_ptr, COLS: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    base = row * COLS
    best_val = tl.full([1], -float('inf'), dtype=tl.float32)[0]
    best_idx = tl.zeros([1], dtype=tl.int32)[0]
    for i in range(0, COLS, 1):
        v = tl.load(x_ptr + base + i)
        if v > best_val:
            best_val = v
            best_idx = i
    result = tl.math.rsqrt(tl.cast(best_idx, tl.float32) + EPS)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        cols = x.shape[1]
        out = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
        _argmax_rsqrt_kernel[(rows,)](x, out, cols, 1e-10)
        return out
