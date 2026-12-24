import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tanh_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    neg_inf = x < tl.full([BLOCK], -float("inf"), dtype=tl.float32)
    y = tl.math.tanh(x)
    y = tl.where(neg_inf, tl.zeros([BLOCK], dtype=tl.float32), y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _isneginf_tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
