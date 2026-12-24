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
        w_ptrs = Wp + n_idx[:, None] * K + k + tl.arange(0, BK)
        xv = tl.load(x_ptrs)
        wv = tl.load(w_ptrs)
        acc += tl.dot(xv, tl.trans(wv))
    bias = tl.load(Bp + n_idx)
    acc = acc + bias[None, :]
    t = tl.math.tanh(acc)
    # compute erf(t / sqrt(2)) using Abramowitz-Stegun style polynomial approx
    # erf(x) ~= sign(x) * (1 - (a1*t + a2*t^2 + a3*t^3) * exp(-x*x))
    # where t = 1 / (1 + p*|x|), p = 0.47047
    # This has max abs error ~1.5e-7
    x_val = t * 0.7071067811865475244
    ax = tl.abs(x_val)
    p_const = 0.47047
    inv_t = 1.0 / (1.0 + p_const * ax)
    poly = inv_t * (0.3480242 + inv_t * (-0.0958798 + inv_t * 0.7478556))
    exp_val = tl.exp(-x_val * x_val)
    erf_val = tl.where(t >= 0, 1.0 - poly * exp_val, -(1.0 - poly * exp_val))
    result = t * 0.5 * (1.0 + erf_val)
    out_ptrs = Outp + m_idx[:, None] * N + n_idx[None, :]
    tl.store(out_ptrs, result)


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
