import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, OUT,
                    N: tl.constexpr,  # columns per row
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)  # one program per row
    base = pid * N

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for off in tl.range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        val = tl.load(X + base + idx, mask=mask, other=0.0)
        e = tl.math.erf(val)
        # torch.any(x, dim=1): nonzero after erf  <=>  x != 0
        nz = (e != 0.0).to(tl.float32)
        acc += nz
    anyval = (tl.sum(acc) > 0.0).to(tl.float32)
    tl.store(OUT + pid, anyval)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.erf(x); torch.any(x, dim=1)
        # The reference reduction is a full-axis reduction.
        #  - flat 1-D input: dim=1 reduces the whole tensor -> 1 element
        #  - row-major (B, ..., L): dim=1 -> per-row reduction over the last axis
        x = x.contiguous()
        if x.dim() == 1:
            B, L = 1, x.numel()
            xr = x.reshape(B, L)
        else:
            B = x.shape[0]
            L = x.shape[-1]
            xr = x.reshape(B, L)
        out = torch.empty((B,), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 128
        grid = (B,)
        _erf_any_kernel[grid](xr, out, L, BLOCK_SIZE=BLOCK_SIZE)
        return out
