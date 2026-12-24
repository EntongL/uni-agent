import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, D, INNER, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    outer = idx // INNER
    inner = idx % INNER
    base = x_ptr + outer * D * INNER + inner
    mn = tl.full([1], float('inf'), dtype=tl.float32)
    for i in range(0, D, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < D
        vals = tl.load(base + offs * INNER, mask=mask, other=float('inf'))
        mn = tl.minimum(mn, tl.min(vals))
    v = tl.min(mn)
    tl.store(out_ptr + idx, v * v)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        outer, d, inner = shape[0], shape[1], shape[2] * shape[3]
        out = torch.empty(outer * inner, device=x.device, dtype=x.dtype)
        _min_mul_kernel[(outer * inner,)](x, out, d, inner, BLOCK=16)
        return out.reshape(shape[0], shape[2], shape[3])
