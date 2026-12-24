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
    y = tl.where(is_neg_inf, 1.0, 0.0)
    y = tl.math.tanh(y) * 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            out = torch.empty_like(x)
            n = x.numel()
            BLOCK = 256
            grid = (triton.cdiv(n, BLOCK),)
            _isneginf_tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        else:
            xs = torch.as_tensor(list(x), dtype=torch.float32)
            out = torch.empty_like(xs)
            n = xs.numel()
            BLOCK = 256
            grid = (triton.cdiv(n, BLOCK),)
            _isneginf_tanh_kernel[grid](xs, out, n, BLOCK=BLOCK)
        return out.tolist()
