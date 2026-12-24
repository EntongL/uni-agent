import torch
import torch.nn as nn
import triton
import triton.language as tl

# log2(e) = 1/ln(2); 2/sqrt(pi) = 1.1283791670955126
_LOG2E = 1.4426950408889634
_SQRT2_OVER_SQRTPI = 1.1283791670955126


@triton.jit
def _pow_erf_kernel(X, Out, power_factor: tl.constexpr, erf_scale: tl.constexpr,
                    N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE
    for _ in range(0, (N - offs - 1) // BLOCK_SIZE + 1):
        mask = offs < N
        x = tl.load(X + offs, mask=mask)

        # --- x^power_factor = sign(x) * exp2(power_factor * log2(|x|)) ---
        ax = tl.abs(x)
        sgn = tl.where(x < 0, -1.0, 1.0)
        p = sgn * tl.exp2(power_factor * tl.log2(ax))

        # --- erf(p * erf_scale) via rational approximation ---
        z = p * erf_scale
        az = tl.abs(z)
        # t = az / (az + 1)  (well-conditioned for small and large az)
        t = az / (az + 1.0)
        t2 = t * t
        poly = ((((-0.124939000165 + 0.199873779309 * t2) * t2
                  + 0.094747825874 * t2) * t2
                + 0.019283913465 * t2) * t2
               + 0.278518538318 * t2)
        # erf(z) = sign(z) * (1 - exp(-z^2) * poly(t))
        ez = tl.exp(-(z * z))
        r = tl.where(z < 0, -1.0, 1.0) * (1.0 - ez * poly)

        tl.store(Out + offs, r, mask=mask)
        offs += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        _pow_erf_kernel[(256,)](
            x, out, self.power_factor, self.erf_scale, N, BLOCK_SIZE
        )
        return out
