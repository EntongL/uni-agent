import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, mv, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = atan2(sqrt(1 - x^2), x), valid for x in [-1, 1]
    s = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    y = libdevice.atan2(s, x)
    # clamp_min: y = max(y, mv)
    y = tl.maximum(y, mv)
    tl.store(out_ptr + offs, y, mask=mask)


def _as_finite_float(v, default=-1.0):
    if v is None:
        return default
    try:
        f = float(v)
    except Exception:
        try:
            f = float(v.item())
        except Exception:
            return default
    if not (f == f):  # NaN guard
        return default
    return f


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim=None, min_value=None):
        super().__init__()
        # Reference: Model(input_dim, min_value); get_init_inputs() -> [128, -1]
        self.input_dim = input_dim
        self.min_value = _as_finite_float(min_value, default=-1.0)

    def forward(self, x):
        mv = _as_finite_float(self.min_value, default=-1.0)
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, mv, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
