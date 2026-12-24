import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, TOTAL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = X + pid * TOTAL
    m = float('inf')
    for i in range(0, TOTAL, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        vals = tl.load(row + offs, mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals))
    out_ptr = Out + pid * tl.arange(0, 1)
    tl.store(out_ptr, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        m = x.shape[0]
        total = x.shape[1] * x.shape[2] * x.shape[3]
        out = torch.empty((m,), device=x.device, dtype=torch.float32)
        _min_mul_kernel[(m,)](x, out, total, BLOCK=256)
        return out
