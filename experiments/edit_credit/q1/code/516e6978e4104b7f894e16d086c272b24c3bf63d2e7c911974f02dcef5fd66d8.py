import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_squeeze_kernel(X, Y, N, M_TOTAL, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M_TOTAL) & (rn[None, :] < N)
    x = tl.load(X + offs, mask=mask)
    big = 1e308 * 1e308  # +inf in fp32
    isinf = (x == big) | (x == -big)
    tl.store(Y + offs, isinf.to(tl.int8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xcont = x.contiguous()
        shp = list(xcont.shape)
        out_shape = [d for d in shp if d != 1]
        numel = xcont.numel()
        if len(out_shape) == 0:
            N = 1
            M_TOTAL = numel
        else:
            N = out_shape[-1]
            M_TOTAL = numel // N
        yflat = torch.empty((M_TOTAL, N), device=xcont.device, dtype=torch.int8)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M_TOTAL, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isinf_squeeze_kernel[grid](xcont, yflat, N, M_TOTAL, BLOCK_M, BLOCK_N)
        ybool = yflat.to(torch.bool)
        if len(out_shape) == 0:
            ybool = ybool.view(())
        else:
            ybool = ybool.view(out_shape)
        return ybool
