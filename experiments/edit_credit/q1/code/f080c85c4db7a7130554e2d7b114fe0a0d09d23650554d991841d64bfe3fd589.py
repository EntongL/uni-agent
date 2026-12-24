import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, mv_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xr = tl.load(x_ptr + offs, mask=mask)
    # clamp domain to [-1, 1] for numerical safety (reference inputs are already in range)
    xc = tl.minimum(tl.maximum(xr, -1.0), 1.0)
    # acos(x) = 2 * atan( sqrt(1 - x^2) / (x + 1) ),  valid for x in [-1, 1], x != -1
    # (equivalent to atan2(sqrt(1-x^2), x); s = sqrt(1-x^2) >= 0 so result lies in [0, pi])
    s = tl.sqrt(tl.maximum(1.0 - xc * xc, 0.0))
    denom = xc + 1.0
    arg = s / tl.where(denom == 0.0, 1.0, denom)
    a = 2.0 * tl.atan(arg)
    a = tl.where(xc == -1.0, 3.14159265358979323846, a)  # endpoint acos(-1) = pi
    # clamp_min: y = max(y, mv); mv loaded from a 0-dim tensor so it is always a tensor
    mv = tl.load(mv_ptr)
    y = tl.maximum(a, mv)
    tl.store(out_ptr + offs, y, mask=mask)


def _resolve_min_value(args, kwargs, default=-1.0):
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
        self.min_value = _resolve_min_value(args, kwargs, default=-1.0)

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
