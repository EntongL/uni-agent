import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, N, C, O, BLOCK_C: tl.constexpr):
    # single program; loops over all output elements e = d*O + o, and over C
    offs_c = tl.arange(0, BLOCK_C)
    for e in tl.range(0, N):
        base = x_ptr + e * C
        m = float('-inf')
        for c in tl.range(0, C, BLOCK_C):
            ptrs = base + (c + offs_c) * O
            mask = (c + offs_c) < C
            v = tl.load(ptrs, mask=mask, other=float('-inf'))
            m = tl.maximum(m, tl.max(v))
        m = tl.where(m == float('-inf'), 0.0, m)
        r = tl.log2(m)
        tl.store(out_ptr + e, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        D, C, O = x.shape[0], x.shape[1], x.shape[2]
        x3 = x.contiguous()
        out = torch.empty((D, 1, O), device=x.device, dtype=x.dtype)

        N = D * O
        BLOCK_C = 512
        grid = (1,)
        _max_log2_kernel[grid](x3, out, N, C, O, BLOCK_C=BLOCK_C)
        return out
