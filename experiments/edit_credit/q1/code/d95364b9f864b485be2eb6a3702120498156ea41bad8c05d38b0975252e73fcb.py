import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, A, R, TAIL, BLOCK: tl.constexpr):
    # X shape: (A, R, TAIL) where TAIL is flattened trailing dims
    # Out shape: (A, TAIL)
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    out_mask = o < A * TAIL
    a = o // TAIL
    b = o % TAIL
    m = tl.full([BLOCK], float('inf'), dtype=tl.float32)
    for start in range(0, R, BLOCK):
        r = start + tl.arange(0, BLOCK)
        r_mask = r < R
        mask = out_mask[:, None] & r_mask[None, :]
        idx = (a[:, None] * R + r[None, :]) * TAIL + b[:, None]
        vals = tl.load(X + idx, mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals, axis=1))
    tl.store(Out + o, m * m, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        a = shape[0]
        r = shape[1]
        tail = 1
        for s in shape[2:]:
            tail *= s
        out_elems = a * tail
        out = torch.empty(out_elems, dtype=x.dtype, device=x.device)
        BLOCK = 32
        grid = ((out_elems + BLOCK - 1) // BLOCK,)
        _min_mul_kernel[grid](x, out, a, r, tail, BLOCK=BLOCK)
        return out.reshape([a] + shape[2:])
