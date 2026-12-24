import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr, out_ptr,
    outer, inner, repeat_times, multiplier,
    BLOCK_INNER: tl.constexpr,
):
    # x shape: [outer, inner]  (2D view; dim being repeated is the middle)
    # out shape: [outer * repeat_times, inner]
    pid = tl.program_id(0)
    # each program handles one (outer_index, inner_block)
    # We launch grid over outer * num_inner_blocks
    num_inner_blocks = tl.cdiv(inner, BLOCK_INNER)
    o_idx = pid // num_inner_blocks
    ib_idx = pid % num_inner_blocks
    if o_idx >= outer:
        return
    inner_off = ib_idx * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
    mask = inner_off < inner
    val = tl.load(x_ptr + o_idx * inner + inner_off, mask=mask, other=0.0) * multiplier
    # output rows for this o_idx: o_idx*repeat_times .. (o_idx+1)*repeat_times
    out_row_start = o_idx * repeat_times
    for r in range(repeat_times):
        tl.store(out_ptr + (out_row_start + r) * inner + inner_off, val, mask=mask)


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
        inner = 1
        for i in range(rep_dim + 1, len(shape)):
            inner *= shape[i]
        mid = shape[rep_dim]
        out_shape = list(shape)
        out_shape[rep_dim] = mid * self.repeat_times
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK_INNER = 128
        num_inner_blocks = (inner + BLOCK_INNER - 1) // BLOCK_INNER
        grid = (outer * num_inner_blocks,)
        _mul_repeat_interleave_kernel[grid](
            x, out,
            outer, inner, self.repeat_times, self.multiplier,
            BLOCK_INNER=BLOCK_INNER,
        )
        return out
