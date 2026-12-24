import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, PRE, L, BLOCK_PRE: tl.constexpr):
    # single program; for each element in the last dim, reduce max over all
    # preceding dims (flattened), then log2.
    offs = tl.arange(0, BLOCK_PRE)
    for l in tl.range(0, L):
        base = x_ptr + l
        m = float('-inf')
        for k in tl.range(0, PRE, BLOCK_PRE):
            ptrs = base + (k + offs) * L
            mask = (k + offs) < PRE
            v = tl.load(ptrs, mask=mask, other=float('-inf'))
            m = tl.maximum(m, tl.max(v))
        m = tl.where(m == float('-inf'), 0.0, m)
        r = tl.log2(m)
        tl.store(out_ptr + l, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x3 = x.contiguous()
        L = x3.shape[-1]
        PRE = x3.numel() // L
        out = torch.empty((L,), device=x.device, dtype=x.dtype)

        BLOCK_PRE = 512
        grid = (1,)
        _max_log2_kernel[grid](x3, out, PRE, L, BLOCK_PRE=BLOCK_PRE)
        return out
