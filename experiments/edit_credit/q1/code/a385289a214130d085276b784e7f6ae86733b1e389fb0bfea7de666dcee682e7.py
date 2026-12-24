import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, TOTAL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # input shape [M, N, 5, 5]; reduce min over dim 1 (N*25 contiguous elems)
    # row pid starts at pid * (N*25)
    row = X + pid * TOTAL
    m = tl.full([1], float('inf'), dtype=tl.float32)
    for i in range(0, TOTAL, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        vals = tl.load(row + offs, mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals))
    result = m
    tl.store(Out + pid, result * result)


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
