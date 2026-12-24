import math

import torch
import triton
import triton.language as tl


@triton.jit
def _round_sinc_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # torch.round == round half to even (banker's rounding)
    fl = tl.floor(x)
    fr = x - fl  # in [0, 1) for all finite x

    # half case: round to even. fl is integer-valued; even iff fl - 2*floor(fl/2) == 0
    fl_even = ((fl - 2.0 * tl.floor(fl * 0.5)) == 0.0)
    half_pick = tl.where(fl_even, fl, fl + 1.0)  # choose even neighbour

    up = fr > 0.5
    dn = fr < 0.5
    rx = tl.where(up, fl + 1.0, tl.where(dn, fl, half_pick))

    # normalized sinc on rounded integer value: sin(pi*rx)/(pi*rx), sinc(0)=1
    denom = rx * 3.141592653589793
    is_zero = denom == 0.0
    safe_denom = tl.where(is_zero, 1.0, denom)
    num = tl.sin(denom)
    sincv = tl.where(is_zero, 1.0, num / safe_denom)

    tl.store(OUT + offs, sincv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_orig = x
        out = torch.empty_like(x_orig, dtype=torch.float32)
        N = x_orig.numel()
        x_flat = x_orig.contiguous()
        out_flat = out.view(-1)

        BLOCK_SIZE = 128
        total_blocks = triton.cdiv(N, BLOCK_SIZE)
        _round_sinc_kernel[(total_blocks,)](x_flat, out_flat, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(1, 1, 10, 10)
    return [x]


def get_init_inputs():
    return []
