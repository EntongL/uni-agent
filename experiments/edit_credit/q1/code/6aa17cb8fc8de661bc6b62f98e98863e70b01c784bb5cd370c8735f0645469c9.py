import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, PRE, L, BLOCK_PRE: tl.constexpr, BLOCK_L: tl.constexpr):
    # program pid handles one o-tile of width BLOCK_L; reduce max over the full
    # PRE plane (flattened D*C) for each l, then log2.
    pid = tl.program_id(0)
    l0 = pid * BLOCK_L
    offs_pre = tl.arange(0, BLOCK_PRE)
    offs_l = tl.arange(0, BLOCK_L)
    m = tl.full([BLOCK_L], float('-inf'), tl.float32)
    for k in tl.range(0, PRE, BLOCK_PRE):
        ptrs = x_ptr + (k + offs_pre)[:, None] * L + (l0 + offs_l)[None, :]
        mask = (k + offs_pre)[:, None] < PRE
        v = tl.load(ptrs, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(v, axis=0))
    m = tl.where(m == float('-inf'), 0.0, m)
    r = tl.log2(m)
    tl.store(out_ptr + (l0 + offs_l), r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x3 = x.contiguous()
        L = x3.shape[-1]
        PRE = x3.numel() // L
        out = torch.empty((L,), device=x.device, dtype=x.dtype)

        BLOCK_PRE = 512
        BLOCK_L = 256
        grid = (triton.cdiv(L, BLOCK_L),)
        _max_log2_kernel[grid](x3, out, PRE, L,
                               BLOCK_PRE=BLOCK_PRE, BLOCK_L=BLOCK_L)
        return out
