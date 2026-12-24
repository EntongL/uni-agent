import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lor_kernel(Xp, Op, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_m = rm < M
    mask_n = rn < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    # forward element out[i,j] uses X[rm[i], rn[j]]
    off_f = rm[:, None] * N + rn[None, :]
    x_f = tl.load(Xp + off_f, mask=mask2d, other=0.0)
    # transpose element out[i,j] uses X[rn[j], rm[i]]
    off_t = rn[None, :] * N + rm[:, None]
    x_t = tl.load(Xp + off_t, mask=mask2d, other=0.0)
    rf = tl.maximum(x_f, 0.0)
    rt = tl.maximum(x_t, 0.0)
    res = (rf > 0.0) | (rt > 0.0)
    tl.store(Op + off_f, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        o = torch.empty((M, N), device=x.device, dtype=torch.bool)
        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _relu_lor_kernel[grid](x, o, M, N, BM=BM, BN=BN)
        return o
