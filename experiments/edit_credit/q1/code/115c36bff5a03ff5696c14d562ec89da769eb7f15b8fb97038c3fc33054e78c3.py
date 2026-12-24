import torch
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    exponent,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Apply power operation: pow(x, exponent)
    xp = tl.math.pow(x, exponent)
    # where(isinf(xp), 0, xp)
    is_inf = tl.isinf(xp)
    res = tl.where(is_inf, 0.0, xp)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        # Choose grid; keep under 65535 programs
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        if total_blocks > 65535:
            # fixed grid loop pattern
            grid = (256,)
            _pow_where_loop_kernel[(grid,)](x, out, n_elements, self.exponent, BLOCK_SIZE)
        else:
            grid = (total_blocks,)
            _pow_where_isinf_kernel[grid](x, out, n_elements, self.exponent, BLOCK_SIZE)
        return out


@triton.jit
def _pow_where_loop_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    exponent,
    BLOCK_SIZE: tl.constexpr,
):
    start_pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    block_size = BLOCK_SIZE
    for block_start in tl.range(start_pid, tl.cdiv(n_elements, block_size), num_programs):
        offsets = block_start * block_size + tl.arange(0, block_size)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        xp = tl.math.pow(x, exponent)
        is_inf = tl.isinf(xp)
        res = tl.where(is_inf, 0.0, xp)
        tl.store(out_ptr + offsets, res, mask=mask)
