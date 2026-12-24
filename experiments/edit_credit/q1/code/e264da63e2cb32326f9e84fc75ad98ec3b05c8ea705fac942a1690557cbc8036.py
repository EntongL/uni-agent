import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_argmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    # torch.round = round half to even
    xr = tl.floor(x + 0.5)
    frac = x - tl.floor(x)
    xr = tl.where((frac == 0.5) & (tl.floor(x) % 2 == 1), tl.floor(x) + 1, xr)
    max_val = tl.max(xr, axis=0)
    is_max = (xr == max_val) & mask
    idx = tl.min(tl.where(is_max, offs, N), axis=0)
    tl.store(out_ptr + row, idx)


class ModelNew(nn.Module):
    def __init__(self, sigma: float):
        super().__init__()
        self.sigma = sigma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty(rows, dtype=torch.int64, device=x.device)
        BLOCK_N = triton.next_power_of_2(cols)
        _round_argmax_kernel[(rows,)](x, out, cols, BLOCK_N=BLOCK_N)
        return out
