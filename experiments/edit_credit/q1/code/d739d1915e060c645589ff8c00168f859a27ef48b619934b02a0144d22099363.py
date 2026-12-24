import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(Xp, Wp, Bp, Outp, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = pid_m * BM
    n_start = pid_n * BN
    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for k in range(0, K, BK):
        x_ptrs = Xp + m_idx[:, None] * K + k + tl.arange(0, BK)
        w_ptrs = Wp + n_idx[None, :] * K + k + tl.arange(0, BK)
        xv = tl.load(x_ptrs, other=0.)
        wv = tl.load(w_ptrs, other=0.)
        acc += tl.dot(xv, tl.trans(wv))
    bias = tl.load(Bp + n_idx)
    acc = acc + bias[None, :]
    t = tl.math.tanh(acc)
    result = t * 0.5 * (1.0 + tl.math.erf(t * 0.7071067811865475))
    out_ptrs = Outp + m_idx[:, None] * N + n_idx[None, :]
    tl.store(out_ptrs, result.to(Outp.dtype))


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        K = x.shape[-1]
        N = self.linear.weight.shape[0]
        BM = 64
        BN = 64
        BK = 32
        grid = (x.shape[0] // BM, N // BN)
        _kernel[grid](x, self.linear.weight, self.linear.bias, out, x.shape[0], N, K, BM=BM, BN=BN, BK=BK)
        return out
