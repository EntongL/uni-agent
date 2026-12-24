import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_logsumexp_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    m = tl.full([1], float('-inf'), dtype=tl.float32)
    s = tl.zeros([1], dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        v = tl.load(base + offs, mask=mask, other=0.0)
        t = tl.sqrt(tl.maximum(0.0, 1.0 - v * v))
        # acos(x) = pi/2 - asin(x); asin(x) = t * P(t^2), t = sqrt(1-x^2)
        t2 = t * t
        p = 1.0 + t2 * (0.16666666666666666
                        + t2 * (0.07546174795013123
                        + t2 * (0.04464285714285714
                        + t2 * (0.03038194444444444
                        + t2 * (0.02237215909090909
                        + t2 * (0.017343055555555556
                        + t2 * (0.013888888888888888
                        + t2 * (0.011458333333333333
                        + t2 * (0.009722222222222222
                        + t2 * (0.008413461538461539
                        + t2 * (0.007407407407407407
                        + t2 * (0.006634615384615385
                        + t2 * (0.006024096385542169
                        + t2 * (0.005533333333333333
                        + t2 * (0.005135135135135135
                        + t2 * (0.004807692307692308
                        + t2 * (0.004535147392290249
                        + t2 * (0.004305555555555556
                        + t2 * (0.004111111111111111
                        + t2 * (0.0039453125)))))))))))))))))))
        a = 1.5707963267948966 - t * p
        m_new = tl.maximum(m, tl.max(a, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(a - m_new), axis=0)
        m = m_new
    result = m + tl.log(s)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        N = x.shape[1]
        BLOCK_N = 1024
        grid = (x.shape[0],)
        _acos_logsumexp_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
