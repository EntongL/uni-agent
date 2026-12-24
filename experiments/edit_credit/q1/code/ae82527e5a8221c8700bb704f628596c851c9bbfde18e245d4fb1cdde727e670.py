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
        # asin(x) = t * P(t^2), t = sqrt(1 - x^2); P is the odd-power series
        # P(u) = sum_{k>=0} (2k)! / (4^k (k!)^2 (2k+1)) * u^k
        t2 = t * t
        p = 0.0
        for k in range(16):
            p = p * t2 + (2.0 * k + 1.0) / (4.0 * k * k + 4.0 * k + 1.0)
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
