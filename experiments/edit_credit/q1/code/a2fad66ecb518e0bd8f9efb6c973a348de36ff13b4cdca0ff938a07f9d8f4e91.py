import torch
import triton
import triton.language as tl


@triton.jit
def _add_nantodnum_scale_kernel(
    x_ptr, y_ptr, out_ptr,
    numel, scale_factor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    r = x + y
    # detect non-finite via finite arithmetic:
    # NaN -> r != r ; +inf -> r > BIG ; -inf -> r < -BIG
    BIG = 3.4028234663852886e38
    posinf = r > BIG
    neginf = r < -BIG
    nan = (r != r)
    r = tl.where(posinf, BIG, r)
    r = tl.where(neginf, -BIG, r)
    r = tl.where(nan, 0.0, r)
    r = r * scale_factor
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _add_nantodnum_scale_kernel[grid](
            x, y, out, numel, self.scale_factor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
