import torch
import triton
import triton.language as tl


@triton.jit
def _add_nan_to_num_kernel(
    X, Y, Out, n_elements, scale, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    s = x + y
    # torch.nan_to_num defaults for float32:
    #   nan -> 0.0, +inf -> +3.4028234663852886e+38, -inf -> -3.4028234663852886e+38
    posinf = tl.full((), 3.4028234663852886e+38, dtype=s.dtype)
    neginf = -posinf
    zero = tl.full((), 0.0, dtype=s.dtype)
    is_nan = tl.math.isnan(s)
    is_posinf = tl.math.isposinf(s)
    is_neginf = tl.math.isneginf(s)
    s = tl.where(is_nan, zero, s)
    s = tl.where(is_posinf, posinf, s)
    s = tl.where(is_neginf, neginf, s)
    out = s * scale
    tl.store(Out + offs, out, mask=mask)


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
        _add_nan_to_num_kernel[grid](x, y, out, n_elements, self.scale_factor, BLOCK_SIZE)
        return out
