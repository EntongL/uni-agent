import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    X,
    Out,
    outer,
    reduce_dim,
    inner,
    BLOCK_I: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # Tensor logical layout: [outer, reduce_dim, inner]
    # 2D grid: (inner // BLOCK_I, outer).
    # Each program handles a BLOCK_I x BLOCK_R tile of (i, r) positions
    # for one fixed `o`, reducing along the r (reduce) axis.
    i0 = tl.program_id(0) * BLOCK_I
    o = tl.program_id(1)
    i_offs = tl.arange(0, BLOCK_I)
    r_offs = tl.arange(0, BLOCK_R)
    i_mask = i0 + i_offs < inner
    r_mask = r_offs < reduce_dim
    mask = i_mask[:, None] & r_mask[None, :]
    # element (o, r, i) is at ((o * reduce_dim + r) * inner + i)
    ptrs = (
        o * reduce_dim * inner
        + r_offs[None, :] * inner
        + i_offs[:, None]
    )
    x = tl.load(X + ptrs, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=1)  # shape [BLOCK_I]
    e = tl.exp(x - x_max[:, None])
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=1)  # shape [BLOCK_I]
    logval = x - x_max[:, None] - tl.log(s)[:, None]
    # tl.abs is not reliable on this backend (it sign-flips instead of
    # negating), so compute |logval| explicitly with a sign-preserving branch.
    zero = tl.zeros([BLOCK_I, BLOCK_R], tl.float32)
    out = tl.where(logval >= zero, logval, -logval)
    tl.store(Out + ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        reduce_dim = 1
        rd = shape[reduce_dim]
        outer = 1
        for d in shape[:reduce_dim]:
            outer *= d
        inner = 1
        for d in shape[reduce_dim + 1:]:
            inner *= d
        out = torch.empty_like(x)
        BLOCK_R = triton.next_power_of_2(rd)
        BLOCK_I = 8
        num_i_blocks = triton.cdiv(inner, BLOCK_I)
        _logsoftmax_abs_kernel[(num_i_blocks, outer)](
            x,
            out,
            outer,
            rd,
            inner,
            BLOCK_I=BLOCK_I,
            BLOCK_R=BLOCK_R,
            num_warps=4,
        )
        return out
