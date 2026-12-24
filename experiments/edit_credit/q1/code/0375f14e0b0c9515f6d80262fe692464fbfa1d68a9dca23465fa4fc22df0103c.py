import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(X, W, OUT, M, N, K, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N * K
    # idx = (m*N + n)*K + k ; channel axis is n (2nd dim of original)
    mk = offs // K
    k = offs % K
    n = mk % N
    m = mk // N
    base = (m * N + n) * K + k
    xv = tl.load(X + base, mask=mask)
    ev = tl.exp(xv)
    wv = tl.load(W + n, mask=mask)
    sel = tl.where(ev >= 0, 1.0, wv)
    res = ev * sel
    tl.store(OUT + base, res, mask=mask)


def _prelu_exp_forward(x, weight):
    M, N, K = x.shape
    total = M * N * K
    x = x.contiguous()
    out = torch.empty_like(x)
    BLOCK = 1024
    grid = (triton.cdiv(total, BLOCK),)
    _prelu_exp_kernel[grid](x, weight, out, M, N, K, BLOCK=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.full((in_features,), 0.25))

    def forward(self, x):
        orig_shape = x.shape
        N = self.in_features
        M = orig_shape[0]
        K = 1
        for i in range(2, len(orig_shape)):
            K = K * orig_shape[i]
        x3 = x.reshape(M, N, K)
        out3 = _prelu_exp_forward(x3, self.weight)
        return out3.reshape(orig_shape)
