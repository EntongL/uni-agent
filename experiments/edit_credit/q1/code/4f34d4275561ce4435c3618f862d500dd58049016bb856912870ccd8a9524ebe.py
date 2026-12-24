import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr, out_ptr,
    outer, mid, inner, repeat_times, multiplier,
    num_tiles,
    BLOCK_INNER: tl.constexpr,
    BLOCK_REP: tl.constexpr,
):
    # x shape: [outer, mid, inner]
    # out shape: [outer, mid * repeat_times, inner]
    # Work is decomposed into tiles over (outer, mid, inner_block).
    num_inner_blocks = tl.cdiv(inner, BLOCK_INNER)
    tiles_per_outer = mid * num_inner_blocks
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for tile in range(pid, num_tiles, nprog):
        ib_idx = tile % num_inner_blocks
        tmp = tile // num_inner_blocks
        m_idx = tmp % mid
        o_idx = tmp // mid
        inner_off = ib_idx * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
        inner_mask = inner_off < inner
        base_in = (o_idx * mid + m_idx) * inner
        val = tl.load(x_ptr + base_in + inner_off, mask=inner_mask, other=0.0) * multiplier
        rep_off = tl.arange(0, BLOCK_REP)
        rep_mask = rep_off < repeat_times
        base_out = (o_idx * (mid * repeat_times) + m_idx * repeat_times) * inner
        out_off = base_out + rep_off[:, None] * inner + inner_off[None, :]
        out_mask = rep_mask[:, None] & inner_mask[None, :]
        tl.store(out_ptr + out_off,
                 tl.broadcast_to(val[None, :], (BLOCK_REP, BLOCK_INNER)),
                 mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        rep_dim = self.input_size
        outer = 1
        for i in range(rep_dim):
            outer *= shape[i]
        mid = shape[rep_dim]
        inner = 1
        for i in range(rep_dim + 1, len(shape)):
            inner *= shape[i]
        out_shape = list(shape)
        out_shape[rep_dim] = mid * self.repeat_times
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK_INNER = 128
        BLOCK_REP = 16
        num_inner_blocks = (inner + BLOCK_INNER - 1) // BLOCK_INNER
        num_tiles = outer * mid * num_inner_blocks
        grid = (256,)
        _mul_repeat_interleave_kernel[grid](
            x, out,
            outer, mid, inner, self.repeat_times, self.multiplier,
            num_tiles,
            BLOCK_INNER=BLOCK_INNER,
            BLOCK_REP=BLOCK_REP,
        )
        return out
