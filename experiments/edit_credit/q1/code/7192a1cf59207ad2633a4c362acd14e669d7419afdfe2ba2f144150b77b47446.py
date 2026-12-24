import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, N, C, O, BLOCK_C: tl.constexpr, BLOCK_O: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)

    o0 = pid_o * BLOCK_O
    offs_o = tl.arange(0, BLOCK_O)
    offs_c = tl.arange(0, BLOCK_C)

    base = x_ptr + (pid_n * N + pid_o) * C
    m = tl.full([BLOCK_O], float('-inf'), tl.float32)
    for c in tl.range(0, C, BLOCK_C):
        ptrs = base + (c + offs_c)[:, None] * O + (o0 + offs_o)[None, :]
        mask = (c + offs_c)[:, None] < C
        v = tl.load(ptrs, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(v, axis=0))

    m = tl.where(m == float('-inf'), 0.0, m)
    r = tl.log2(m)

    out_base = out_ptr + (pid_n * N + pid_o) * O
    optr = out_base + (o0 + offs_o)
    tl.store(optr, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        orig_shape = x.shape
        D, C, O = orig_shape[0], orig_shape[1], orig_shape[2]
        N = D * O
        x3 = x.contiguous()

        out = torch.empty((D, 1, O), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        BLOCK_O = 64
        grid = (N, triton.cdiv(O, BLOCK_O))
        _max_log2_kernel[grid](x3, out, N, C, O, BLOCK_C=BLOCK_C, BLOCK_O=BLOCK_O)
        return out
