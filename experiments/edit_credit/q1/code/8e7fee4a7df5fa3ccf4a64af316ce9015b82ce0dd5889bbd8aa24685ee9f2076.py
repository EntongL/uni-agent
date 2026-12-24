import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tanh_kernel(x_ptr, out_ptr, n):
    pid = tl.program_id(0)
    if pid < n:
        x = tl.load(x_ptr + pid)
        # negative infinity: x < 0 and x == -x  (True only for -inf)
        is_neg_inf = (x < 0) & (x == -x)
        y = tl.where(is_neg_inf, 1.0, 0.0)
        y = tl.math.tanh(y)
        tl.store(out_ptr + pid, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (n,)
        _isneginf_tanh_kernel[grid](x, out, n)
        return out
