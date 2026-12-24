import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, mv_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = atan2(sqrt(1 - x^2), x), valid for x in [-1, 1]
    s = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    y = libdevice.atan2(s, x)
    # clamp_min via a scalar loaded from a 0-dim tensor pointer (always a tensor)
    mv = tl.load(mv_ptr)
    y = tl.maximum(y, mv)
    tl.store(out_ptr + offs, y, mask=mask)


def _resolve_min_value(*args, **kwargs, default=-1.0):
    # get_init_inputs() -> [128, -1] : (input_dim, min_value)
    cand = None
    if "min_value" in kwargs:
        cand = kwargs["min_value"]
    elif len(args) >= 2:
        cand = args[1]
    elif len(args) == 1:
        cand = args[0]
    if cand is None:
        return default
    try:
        return float(cand)
    except Exception:
        try:
            return float(cand.item())
        except Exception:
            return default


class ModelNew(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.input_dim = kwargs.get("input_dim", args[0] if len(args) >= 1 else None)
        mv = _resolve_min_value(*args, **kwargs, default=-1.0)
        self.min_value = mv
        # host-side python float threshold, materialised per-call as a 0-dim tensor

    def forward(self, x):
        mv = float(self.min_value)
        mv_t = torch.tensor(mv, dtype=x.dtype, device=x.device)
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, mv_t, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
