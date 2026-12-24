import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_diag_kernel(x_ptr, out_ptr, M, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        x = x.reshape(-1)
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(rows)
        _flatten_diag_kernel[(1,)](x, out, rows, BLOCK=BLOCK)
        return out
