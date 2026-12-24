import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    X,
    Out,
    reduce_dim,
    inner,
    BLOCK_R: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    # Tensor logical layout: [outer, reduce_dim, inner]
    # Grid: (inner // BLOCK_I, outer). Each program handles one `o`
    # and a BLOCK_I slice of the inner dim, looping over all inner tiles.
    i0 = tl.program_id(0) * BLOCK_I
    o = tl.program_id(1)
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < reduce_dim
    i_offs = i0 + tl.arange(0, BLOCK_I)

    # Pass 1: find max over the reduce dim for this inner slice.
    x_max = tl.full([BLOCK_I], float("-inf"), tl.float32)
    for r in range(0, reduce_dim, BLOCK_R):
        rm = (r + r_offs) < reduce_dim
        mask = rm[None, :] & (i_offs < inner)[:, None]
        ptrs = o * reduce_dim * inner + (r + r_offs)[None, :] * inner + i_offs[:, None]
        x = tl.load(X + ptrs, mask=mask, other=float("-inf"))
        x_max = tl.maximum(x_max, tl.max(x, axis=1))

    # Pass 2: accumulate sum of exp(x - max).
    total = tl.zeros([BLOCK_I], tl.float32)
    for r in range(0, reduce_dim, BLOCK_R):
        rm = (r + r_offs) < reduce_dim
        mask = rm[None, :] & (i_offs < inner)[:, None]
        ptrs = o * reduce_dim * inner + (r + r_offs)[None, :] * inner + i_offs[:, None]
        x = tl.load(X + ptrs, mask=mask, other=float("-inf"))
        e = tl.exp(x - x_max[:, None])
        e = tl.where(mask, e, 0.0)
        total += tl.sum(e, axis=1)

    log_s = tl.log(total)

    # Pass 3: compute |logsoftmax| and store.
    for r in range(0, reduce_dim, BLOCK_R):
        rm = (r + r_offs) < reduce_dim
        mask = rm[None, :] & (i_offs < inner)[:, None]
        ptrs = o * reduce_dim * inner + (r + r_offs)[None, :] * inner + i_offs[:, None]
        x = tl.load(X + ptrs, mask=mask, other=float("-inf"))
        out = x - x_max[:, None] - log_s[:, None]
        out = tl.abs(out)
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
        BLOCK_I = 128
        num_i_blocks = triton.cdiv(inner, BLOCK_I)
        _logsoftmax_abs_kernel[(num_i_blocks, outer)](
            x,
            out,
            rd,
            inner,
            BLOCK_R=BLOCK_R,
            BLOCK_I=BLOCK_I,
            num_warps=4,
        )
        return out
