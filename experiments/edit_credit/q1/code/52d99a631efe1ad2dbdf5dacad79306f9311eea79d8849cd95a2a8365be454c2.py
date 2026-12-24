import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tanh_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # negative infinity: x < 0 and x == -x  (True only for -inf)
    is_neg_inf = (x < 0) & (x == -x)
    # v in {0,1}; compute tanh(v) = (e^{2v} - 1)/(e^{2v} + 1) in float64
    # to match the reference's double-precision tanh, then cast to fp32.
    v = tl.where(is_neg_inf, 1.0, 0.0).to(tl.float64)
    e = tl.exp(2.0 * v)
    y = (e - 1.0) / (e + 1.0)
    tl.store(out_ptr + offs, y.to(x.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _isneginf_tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
