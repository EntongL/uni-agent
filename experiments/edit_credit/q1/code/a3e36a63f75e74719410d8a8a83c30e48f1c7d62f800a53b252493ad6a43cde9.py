import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_fp_kernel(x_ptr, out_ptr, N, power_i, power_frac, BLOCK_SIZE: tl.constexpr):
    # pow(cos(x), power) with power = power_i + power_frac.
    # log/exp product is the only generic pow producer; integer even powers are
    # replaced by sign-exact repeated cos multiplies (fp32, no pow libm).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.cos(x)
    cs = tl.maximum(c, 1e-30)
    lnc = tl.log(cs)
    r = tl.exp((power_i + power_frac) * lnc)
    pi = power_i.to(tl.int32)
    r = tl.where((power_frac == 0.0) & (pi == 2), c * c, r)
    c2 = c * c
    r = tl.where((power_frac == 0.0) & (pi == 4), c2 * c2, r)
    r = tl.where((power_frac == 0.0) & (pi == 3), c2 * c, r)
    r = tl.where((power_frac == 0.0) & (pi == 5), c2 * c2 * c, r)
    c3 = c2 * c
    r = tl.where((power_frac == 0.0) & (pi == 6), c3 * c3, r)
    tl.store(out_ptr + offs, r, mask=mask)


@triton.jit
def _pow2_scalar_kernel(x_ptr, out_ptr, power_i, power_frac):
    c = tl.cos(tl.load(x_ptr))
    cs = tl.maximum(c, 1e-30)
    lnc = tl.log(cs)
    r = tl.exp((power_i + power_frac) * lnc)
    pi = power_i.to(tl.int32)
    r = tl.where((power_frac == 0.0) & (pi == 2), c * c, r)
    c2 = c * c
    r = tl.where((power_frac == 0.0) & (pi == 4), c2 * c2, r)
    r = tl.where((power_frac == 0.0) & (pi == 3), c2 * c, r)
    r = tl.where((power_frac == 0.0) & (pi == 5), c2 * c2 * c, r)
    c3 = c2 * c
    r = tl.where((power_frac == 0.0) & (pi == 6), c3 * c3, r)
    tl.store(out_ptr, r)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_floating_point():
            xf = x.contiguous()
        else:
            xf = x.contiguous().to(torch.float32)
        flat = xf.reshape(-1)
        N = flat.numel()
        dev = flat.device
        out = torch.empty_like(flat)
        if N == 0:
            return out.reshape(x.shape)
        pi = int(self.power)
        fr = float(self.power) - pi
        if N == 1:
            _pow2_scalar_kernel[(1,)](flat, out, pi, fr)
        else:
            BS = 256
            _cos_pow_fp_kernel[((N + BS - 1) // BS,)](flat, out, N, pi, fr, BLOCK_SIZE=BS)
        return out.reshape(x.shape)
