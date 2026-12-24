import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_squeeze_kernel(X, Y, M, N, M_TOTAL, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # X has logical 2D shape (M_TOTAL, N) after squeezing leading singleton dims.
    # M_TOTAL * N == numel, contiguous.
    offs = rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M_TOTAL) & (rn[None, :] < N)
    x = tl.load(X + offs, mask=mask)
    isinf = tl.isinf(x)
    # Write to output 2D (M, N)
    out_m = rm[:, None]
    # Since squeeze removes leading 1-dims, output is (M,N) but flattened same as X logical.
    # Map flat index back to (M,N) out. out row index = offs // N but that's same rm since M_TOTAL=M.
    tl.store(Y + out_m * N + rn[None, :], isinf.to(tl.int8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xcont = x.contiguous()
        nd = xcont.dim()
        # Determine squeezed shape
        shp = list(xcont.shape)
        out_shape = [d for d in shp if d != 1]
        numel = xcont.numel()
        # Represent as 2D: last dim = N, M_TOTAL = numel // N
        if len(out_shape) == 0:
            N = 1
            M_TOTAL = numel
        else:
            N = out_shape[-1]
            M_TOTAL = numel // N
        # out logical dims for storage: we flatten to (M_TOTAL, N) then view to out_shape
        yflat = torch.empty((M_TOTAL, N), device=xcont.device, dtype=torch.int8)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M_TOTAL, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isinf_squeeze_kernel[grid](xcont, yflat, M_TOTAL, N, M_TOTAL, BLOCK_M, BLOCK_N)
        # convert int8 bool-ish to torch bool and reshape
        ybool = yflat.to(torch.bool)
        if len(out_shape) == 0:
            ybool = ybool.view(())
        else:
            ybool = ybool.view(out_shape)
        return ybool
