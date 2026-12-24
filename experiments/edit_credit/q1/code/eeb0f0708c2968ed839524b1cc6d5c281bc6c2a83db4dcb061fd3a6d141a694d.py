import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, diag, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    offs = rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, None] < N)

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    keep = (rn[None, :] - rm[:, None]) >= diag
    x = tl.where(keep, x, 0.0)

    # Python/PyTorch remainder semantics (Euclidean, sign follows divisor)
    # fmod = x - floor(x/3)*3 ; if negative add divisor
    x = tl.fma(tl.floor(x / 3.0), -3.0, x)
    x = tl.where(x < 0, x + 3.0, x)

    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_remainder_kernel[grid](x, out, self.diagonal, M, N, BM=BM, BN=BN)
        return out
