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
        # acos(x) = pi/2 - asin(x); asin(x) = 2*atan(sqrt((1-x)/(1+x)))
        # atan(y) = asin(y / sqrt(1 + y^2)); numerically stable for x in [-0.9999, 0.9999].
        y = tl.sqrt((1.0 - v) / (1.0 + v))
        a = 1.5707963267948966 - 2.0 * tl.asin(y / tl.sqrt(1.0 + y * y))
        m_new = tl.maximum(m, tl.max(a, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(a - m_new), axis=0)
        m = m_new
    result = m + tl.log(s)
    tl.store(out_ptr + row, tl.max(result, axis=0))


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
