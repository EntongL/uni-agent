import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_add_kernel(X, DET, TRI, OUT, M, N,
                     BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_m = rm < M
    mask_n = rn < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    xptr = X + rm[:, None] * N + rn[None, :]
    dptr = DET + rm[:, None] * N + rn[None, :]
    tptr = TRI + rm[:, None] * N + rn[None, :]
    optr = OUT + rm[:, None] * N + rn[None, :]
    x = tl.load(xptr, mask=mask2d, other=0.0)
    # tril: keep where col <= row (diagonal=0)
    tril_mask = rn[None, :] <= rm[:, None]
    x = tl.where(tril_mask & mask2d, x, 0.0)
    d = tl.load(dptr, mask=mask2d, other=0.0)
    t = tl.load(tptr, mask=mask2d, other=0.0)
    res = x + d + t
    tl.store(optr, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, detach_shape, tril_shape):
        super().__init__()
        self.detach = nn.Parameter(torch.randn(detach_shape))
        self.tril = nn.Parameter(torch.randn(tril_shape))

    def forward(self, x):
        x = torch.detach(x)
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _tril_add_kernel[grid](x, self.detach, self.tril, out, M, N, BM=BM, BN=BN)
        return out
