import torch
import triton
import triton.language as tl


@triton.jit
def _add_nanttonum_scale_kernel(xp, yp, op, n_elements, scale_factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(xp + offs, mask=mask)
    y = tl.load(yp + offs, mask=mask)
    s = x + y
    # NaN is the only value not equal to itself. inf == inf is True.
    notnan = (s == s)
    # Map NaN -> 0.0 (torch.nan_to_num default nan=0.0)
    s = tl.where(notnan, s, 0.0)
    # Clamp +inf -> max float, -inf -> -max float via magnitude threshold.
    big = tl.abs(s) > 1e18
    posinf = big & (s > 0)
    neginf = big & (s < 0)
    s = tl.where(posinf, 1.7976931348623157e308, s)
    s = tl.where(neginf, -1.7976931348623157e308, s)
    s = s * scale_factor
    tl.store(op + offs, s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _add_nanttonum_scale_kernel[grid](
            x, y, out, n_elements, self.scale_factor, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
