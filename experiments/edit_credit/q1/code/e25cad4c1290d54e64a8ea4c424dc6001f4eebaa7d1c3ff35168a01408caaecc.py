import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         C, M,
                         BM: tl.constexpr,
                         BC: tl.constexpr):
    pid0 = tl.program_id(0)
    m0 = pid0 * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_c = tl.arange(0, BC)
    mask = (offs_m[:, None] < M) & (offs_c[None, :] < C)
    offs = offs_m[:, None] * C + offs_c[None, :]
    x = tl.load(X + offs, mask=mask)
    x = tl.math.tanh(x)
    mx = tl.max(x, axis=1)
    mx = mx[:, None]
    ex = tl.exp(x - mx)
    denom = tl.sum(ex, axis=1)
    denom = denom[:, None]
    y = ex / denom
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        C = orig_shape[1]
        x2 = x.reshape(-1, C)
        M = x2.shape[0]
        out = torch.empty_like(x2)
        BC = max(16, triton.next_power_of_2(C))
        BM = 64
        grid = (triton.cdiv(M, BM),)
        _tanh_softmax_kernel[grid](x2, out, C, M, BM=BM, BC=BC)
        return out.reshape(orig_shape)
