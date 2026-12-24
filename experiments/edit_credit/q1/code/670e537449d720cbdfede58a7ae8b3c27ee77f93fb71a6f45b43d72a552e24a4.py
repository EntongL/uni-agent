import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_fill_kernel(
    x_ptr,
    out_ptr,
    N,
    divide_by_f,   # fp32 runtime scalar
    mask_value_f,  # fp32 runtime scalar
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < N
    xf = tl.load(x_ptr + offs, mask=valid, other=0.0)
    # torch.remainder(x, d) == x - d * floor(x / d).  Built from basic ops only
    # (this Ascend/Triton build exposes no tl.fmod / tl.math.fmod builtin).
    q = tl.floor(xf / divide_by_f)
    xr = xf - divide_by_f * q
    hit = (xr == mask_value_f)
    zero = tl.zeros_like(xr)
    yf = tl.where(hit, zero, xr)
    tl.store(out_ptr + offs, yf, mask=valid)


def _scalar_f(v):
    """Coerce a python int / 0-d tensor / float to a plain python float for a Triton fp32 scalar arg."""
    if isinstance(v, torch.Tensor):
        return float(v.detach().float().reshape(()).item())
    return float(v)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = divide_by
        self.mask_value = mask_value
        self._db_f = _scalar_f(divide_by)
        self._mv_f = _scalar_f(mask_value)

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        if N == 0:
            return y
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rem_eq_fill_kernel[grid](x, y, N, self._db_f, self._mv_f, BLOCK_SIZE=BLOCK_SIZE)
        return y
