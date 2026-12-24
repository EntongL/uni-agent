import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(X, O,
                    N, C, H, W, H2, W2,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    cpid = pid // H
    hid = pid % H
    n = cpid // C
    c = cpid % C

    # source input base
    xbase = ((n * C + c) * H + hid) * W
    # destination output base (interior start: oc=c+1, oh=hid+1)
    obase = ((n * C + (c + 1)) * H2 + (hid + 1)) * W2

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W

    xrow = tl.load(X + xbase + offs, mask=mask, other=0.0)
    xrow_e = tl.exp(xrow)

    tl.store(O + obase + offs, xrow_e, mask=mask)


@triton.jit
def _const_border_kernel(O, H, W, H2, W2, PV,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // W2
    col0 = pid % W2
    offs = tl.arange(0, BLOCK_SIZE)
    col = col0 + offs
    colmask = col < W2

    is_left = (col < 1) & (row >= 1) & (row < H2 - 1)
    is_right = (col == W2 - 1) & (row >= 1) & (row < H2 - 1)
    top_or_bottom = (row == 0) | (row == H2 - 1)
    mask = (is_left | is_right | top_or_bottom) & colmask

    tl.store(O + row * W2 + col, tl.full((BLOCK_SIZE,), PV, tl.float32), mask=mask)


def _ncbwp(x):
    N, C, H, W = x.shape
    return N, C, H, W


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x):
        N, C, H, W = _ncbwp(x)
        H2 = H + 2
        W2 = W + 2
        x32 = x.float().contiguous()
        O = torch.empty((N, C, H2, W2), device=x.device, dtype=x32.dtype)

        _exp_pad_kernel[(N * C * H,)](
            x32, O, N, C, H, W, H2, W2,
            BLOCK_SIZE=triton.next_power_of_2(W),
        )
        _const_border_kernel[(H2 * W2,)](
            O, H, W, H2, W2, self.padding_value,
            BLOCK_SIZE=triton.next_power_of_2(W2),
        )
        return O


def get_inputs():
    return [torch.randn(8, 3, 16, 16)]


def get_init_inputs():
    return [3, 0.0]
