import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    row0 = tl.program_id(0)
    col0 = tl.program_id(1)
    r = row0 * BM + tl.arange(0, BM)
    c = col0 * BN + tl.arange(0, BN)
    # source row for relu is r // 2
    src = r // 2
    offs = src[:, None] * N + c[None, :]
    mask = (r[:, None] < M) & (c[None, :] < N)
    v = tl.load(X + offs, mask=mask)
    v = tl.maximum(v, 0.0)
    ooffs = r[:, None] * N + c[None, :]
    tl.store(OUT + ooffs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        OUT_M = M * 2
        out = torch.empty((OUT_M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 128
        grid = (triton.cdiv(OUT_M, BM), triton.cdiv(N, BN))
        _relu_repeat_kernel[grid](x, out, OUT_M, N, BM=BM, BN=BN)
        return out
