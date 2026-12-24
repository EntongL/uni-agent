import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, PRE, L, BLOCK_L: tl.constexpr):
    # program pid handles one o-tile of width BLOCK_L.  For each l in the tile,
    # scalar-reduce the max over the full PRE plane (flattened D*C), then log2.
    pid = tl.program_id(0)
    l0 = pid * BLOCK_L
    offs_l = tl.arange(0, BLOCK_L)
    r = tl.full([BLOCK_L], float('-inf'), tl.float32)
    for j in tl.range(0, BLOCK_L):
        l = l0 + j
        m = float('-inf')
        for k in tl.range(0, PRE):
            val = tl.load(x_ptr + k * L + l)
            m = tl.maximum(m, val)
        m = tl.where(m == float('-inf'), 0.0, m)
        r = tl.where(offs_l == j, tl.log2(m), r)
    tl.store(out_ptr + (l0 + offs_l), r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x3 = x.contiguous()
        L = x3.shape[-1]
        PRE = x3.numel() // L
        out = torch.empty((L,), device=x.device, dtype=x.dtype)

        BLOCK_L = 64
        grid = (triton.cdiv(L, BLOCK_L),)
        _max_log2_kernel[grid](x3, out, PRE, L, BLOCK_L=BLOCK_L)
        return out
