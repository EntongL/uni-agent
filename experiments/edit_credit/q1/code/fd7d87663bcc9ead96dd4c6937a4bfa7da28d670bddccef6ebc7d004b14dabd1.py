import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr, out_ptr,
    outer, mid, inner, repeat_times, multiplier,
    BLOCK_INNER: tl.constexpr,
):
    # x shape: [outer, mid, inner]
    # out shape: [outer, mid * repeat_times, inner]
    # Each program handles one (outer_idx, mid_idx, inner_block)
    num_inner_blocks = tl.cdiv(inner, BLOCK_INNER)
    pid = tl.program_id(0)
    ib_idx = pid % num_inner_blocks
    tmp = pid // num_inner_blocks
    m_idx = tmp % mid
    o_idx = tmp // mid
    if o_idx >= outer:
        return
    inner_off = ib_idx * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
    mask = inner_off < inner
    base_in = (o_idx * mid + m_idx) * inner
    val = tl.load(x_ptr + base_in + inner_off, mask=mask, other=0.0) * multiplier
    base_out = (o_idx * (mid * repeat_times) + m_idx * repeat_times) * inner
    for r in range(repeat_times):
        tl.store(out_ptr + base_out + r * inner + inner_off, val, mask=mask)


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
        num_inner_blocks = (inner + BLOCK_INNER - 1) // BLOCK_INNER
        grid = (outer * mid * num_inner_blocks,)
        _mul_repeat_interleave_kernel[grid](
            x, out,
            outer, mid, inner, self.repeat_times, self.multiplier,
            BLOCK_INNER=BLOCK_INNER,
        )
        return out
