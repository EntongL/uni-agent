import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, REDUCE, OUT_ELEMS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    out_idx = pid * BLOCK + tl.arange(0, BLOCK)
    out_mask = out_idx < OUT_ELEMS
    m = tl.full([BLOCK], float('inf'), dtype=tl.float32)
    for start in range(0, REDUCE, BLOCK):
        r = start + tl.arange(0, BLOCK)
        r_mask = r < REDUCE
        mask = out_mask[:, None] & r_mask[None, :]
        vals = tl.load(X + out_idx[:, None] * REDUCE + r[None, :], mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals, axis=1))
    tl.store(Out + out_idx, m * m, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        reduce_dim = shape[1]
        out_shape = shape[:1] + shape[2:]
        out_elems = 1
        for s in out_shape:
            out_elems *= s
        out = torch.empty(out_elems, dtype=x.dtype, device=x.device)
        BLOCK = 64
        grid = ((out_elems + BLOCK - 1) // BLOCK,)
        _min_mul_kernel[grid](x, out, reduce_dim, out_elems, BLOCK=BLOCK)
        return out.reshape(out_shape)
