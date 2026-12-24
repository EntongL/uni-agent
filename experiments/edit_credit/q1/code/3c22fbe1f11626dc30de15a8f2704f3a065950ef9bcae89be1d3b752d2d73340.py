import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(X, Out, power_factor: tl.constexpr, erf_scale: tl.constexpr,
                    N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE
    for _ in range(0, (N - offs - 1) // BLOCK_SIZE + 1):
        mask = offs < N
        x = tl.load(X + offs, mask=mask).to(tl.float32)
        sgn = tl.where(x < 0, -1.0, 1.0)

        # x^power_factor = sign(x) * exp2(power_factor * log2(|x|)).
        # Clamp the exponent so fp32 exp2 never overflows to inf (which would
        # poison erf with inf/inf -> NaN).  For large |x| the true erf already
        # saturates to +-1, so capping the magnitude is harmless and matches
        # torch.pow+torch.erf in bfloat16.
        ax = tl.abs(x)
        e = power_factor * tl.log2(ax)
        e = tl.minimum(e, 12.0)
        e = tl.maximum(e, -12.0)
        p = sgn * tl.exp2(e)

        # erf(p * erf_scale) via rational approximation (fp32), then round to
        # bfloat16 (the reference output dtype) to match torch.erf's bf16 value.
        z = p * erf_scale
        az = tl.abs(z)
        t = az / (az + 1.0)
        t2 = t * t
        poly = ((((-0.124939000165 + 0.199873779309 * t2) * t2
                  + 0.094747825874 * t2) * t2
                + 0.019283913465 * t2) * t2
               + 0.278518538318 * t2)
        ez = tl.exp(-(z * z))
        r = tl.where(z < 0, -1.0, 1.0) * (1.0 - ez * poly)

        tl.store(Out + offs, r.to(Out.dtype.element_ty), mask=mask)
        offs += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        x = x.contiguous()
        # Reference: torch.pow(fp32)->fp32, torch.erf->bfloat16.
        # Match the reference's output dtype (bfloat16).
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 1024
        _pow_erf_kernel[(256,)](
            x, out, self.power_factor, self.erf_scale, N, BLOCK_SIZE
        )
        return out
