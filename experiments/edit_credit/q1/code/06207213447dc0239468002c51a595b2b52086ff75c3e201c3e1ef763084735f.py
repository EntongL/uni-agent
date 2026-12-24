import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, OUT,
                    N: tl.constexpr,  # columns per row (feature * other)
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
        orig_shape = x.shape
        ndim = x.dim()
        x = x.reshape(orig_shape[0], -1)
        B, N = x.shape
        out = torch.empty((B,), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 128
        grid = (B,)
        _erf_any_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
