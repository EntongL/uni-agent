import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_diag_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    vals = tl.load(x_ptr + pid * N + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        M = x.shape[0]
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(M)
        _flatten_diag_kernel[(1,)](x, out, M, x.shape[-1] if x.dim() > 1 else M, BLOCK=BLOCK)
        return out
