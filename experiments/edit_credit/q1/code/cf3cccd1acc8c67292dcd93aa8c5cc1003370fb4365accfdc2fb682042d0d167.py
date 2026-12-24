import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# out[r, c] = avg_pool1d(mish(x), kernel_size=2, stride=2)[r, c]
#           = 0.5 * ( mish(x[r, 2c]) + mish(x[r, 2c+1]) )
# mish(t) = t * tanh(softplus(t))  ==  torch F.mish.
# softplus(t) = log1p(exp(t));  for small |t| log1p(exp(t)) = ln2 + t/2 + ... (smooth,
# no cancellation), so tanh(softplus(t)) stays accurate there and stays finite for large t.
# All math in fp32 (x is randn fp32); only the store casts to the output dtype.
@triton.jit
def _mish_avgpool1d_kernel(x_ptr, y_ptr, N, NOUT, out_dtype, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) + tl.arange(0, BLOCK)
    xrow = x_ptr + r * N
    ok = c < NOUT
    a = tl.load(xrow + 2 * c, mask=ok, other=0.0).to(tl.float32)
    b = tl.load(xrow + 2 * c + 1, mask=ok, other=0.0).to(tl.float32)
    ma = a * tl.tanh(tl.log1p(tl.exp(a)))
    mb = b * tl.tanh(tl.log1p(tl.exp(b)))
    res = 0.5 * (ma + mb)
    tl.store(y_ptr + r * NOUT + c, res.to(out_dtype), mask=ok)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, L = x.shape
        NOUT = L // 2
        y = torch.empty((B, NOUT), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (B, triton.cdiv(NOUT, BLOCK))
        _mish_avgpool1d_kernel[grid](x, y, L, NOUT, x.dtype, BLOCK=BLOCK)
        return y.contiguous()
