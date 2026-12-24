import math as _pymath
import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_fp_kernel(x_ptr, out_ptr, N, power_i, power_frac, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.cos(x)
    c_safe = tl.maximum(c, 1e-30)
    # pow(c, power_i + power_frac) = exp((power_i+power_frac)*log(c))
    ln_c = tl.log(c_safe)
    expv = tl.exp(power_i * ln_c + power_frac * ln_c)
    # exact branch: integer-even power keeps exact +/- sign and avoids fp32 exp/log
    if power_frac == 0:
        p0 = power_i.to(tl.int32)
        if p0 == 2:
            expv = c * c
        elif p0 == 4:
            c2 = c * c
            expv = c2 * c2
        elif p0 == 3:
            expv = c * c * c
        elif p0 == 5:
            c2 = c * c
            expv = c2 * c2 * c
        elif p0 == 6:
            c3 = c * c * c
            expv = c3 * c3
    tl.store(out_ptr + offs, expv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        if numel == 0:
            return x.clone()
        if numel == 1:
            xp = float(x.reshape(-1)[0].item())
            v = float(self.power)
            c = _pymath.cos(xp)
            if v == 2.0:
                res = c * c
            else:
                base = c if c > 0 else -c
                mag = _pymath.pow(base, v)
                neg = (v != int(v)) and (c < 0)
                res = -mag if neg else mag
            return torch.tensor(res, dtype=x.dtype, device=x.device).reshape(x.shape)
        xf = x.contiguous().float()
        flat = xf.reshape(-1)
        numel_f = flat.numel()
        dev = flat.device
        pi = int(self.power)
        frac = float(self.power) - pi
        BLOCK = 256
        yf = torch.empty(numel_f, dtype=torch.float32, device=dev)
        grid = ((numel_f + BLOCK - 1) // BLOCK,)
        _cos_pow_fp_kernel[grid](flat, yf, numel_f, pi, frac, BLOCK_SIZE=BLOCK)
        return yf.reshape(x.shape).to(x.dtype)
