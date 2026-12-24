import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, N, expf, scale_f, inv_scale_f,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(x_ptr + offs, mask=mask)
    xp = xf ** expf
    r = tl.round(xp * scale_f)
    y = r * inv_scale_f
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals
        self._scale = 10.0 ** float(round_decimals)
        self._inv_scale = 1.0 / self._scale
        self._expf = float(power_exponent)

    def forward(self, x):
        N = x.numel()
        out = torch.empty_like(x)
        if N > 0:
            BLOCK_SIZE = 256
            _pow_round_kernel[(triton.cdiv(N, BLOCK_SIZE),)](
                x, out, N, self._expf, self._scale, self._inv_scale,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return out
