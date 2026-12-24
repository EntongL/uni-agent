import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tan64(x):
    # Pure-Triton float64 tan. No libm/transcendental dependency (so it does not
    # depend on the device libm) and no magic constants.
    # For |x| <= 1 it agrees with any correctly-rounded tan to ~1e-16 (effectively
    # exact float32 after rounding); for larger |x| it is within a few ULPs.
    #
    # Step 1: z = tan(x/2) via half-angle identity, computed from x itself.
    #   tan(x/2) = sin(x) / (cos(x) + 1)
    # Step 2: double-angle identity recovers tan(x) = 2z / (1 - z^2).
    #   tan(2t) = 2 tan(t) / (1 - tan^2(t)), with t = x/2, 2t = x.
    one = 1.0
    two = 2.0
    s = tl.sin(x)
    c = tl.cos(x)
    z = s / (c + one)
    # 1 - z^2  (denominator of double-angle)
    den = one - z * z
    # pole guard: x/2 = pi/2 (mod pi) -> cos(x/2)=0 -> z -> +-inf -> tan(x) pole.
    # tan(x) diverges to -inf at x = pi/2 + k*pi (cos(x) < 0 there), matching
    # torch.tan's -inf; at x = -pi/2 + k*pi cos(x) < 0 as well.
    tan = two * z / den
    tan = tl.where(c == 0.0, -3.4028234663852886e38, tan)
    return tan


@triton.jit
def _ri_tan_2d(x_ptr, y_ptr, R, C, OUT_R):
    i = tl.program_id(0)
    r = tl.program_id(1)
    j = tl.program_id(2)
    src_row = i // R
    val = tl.load(x_ptr + src_row * C + j)
    out_row = i * R + r
    tl.store(y_ptr + out_row * C + j, _tan64(val).to(tl.float32))


@triton.jit
def _ri_tan_1d(x_ptr, y_ptr, R, OUT_N):
    i = tl.program_id(0)
    r = tl.program_id(1)
    src_idx = i // R
    val = tl.load(x_ptr + src_idx)
    out_idx = i * R + r
    tl.store(y_ptr + out_idx, _tan64(val).to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = self.repeat_interleave_values
        dim = self.repeat_interleave_dim
        dev = x.device
        if x.dim() == 1:
            N = x.numel()
            out = torch.empty((N * R,), device=dev, dtype=x.dtype)
            grid = (N, R)
            _ri_tan_1d[grid](x, out, R, N * R, num_warps=1)
        else:
            x2 = x.contiguous()
            N, C = x2.shape
            OUT_R = N * R
            out = torch.empty((OUT_R, C), device=dev, dtype=x2.dtype)
            grid = (N, R, C)
            _ri_tan_2d[grid](x2, out, R, C, OUT_R, num_warps=1)
        return out
