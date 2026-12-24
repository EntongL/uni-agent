import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_round_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # torch.log1p(x) = ln(1 + x); compute via tl.log for x >= -1.
    v = tl.log(1.0 + x)
    # torch.round uses banker's rounding (round half to even).
    f = tl.floor(v)
    r = v - f
    rounded = tl.where(
        r < 0.5,
        f,
        tl.where(
            r > 0.5,
            f + 1.0,
            tl.where(f % 2.0 == 0.0, f, f + 1.0),
        ),
    )
    tl.store(out_ptr + offsets, rounded, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log1p_round_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
