import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(x_ptr, out_ptr,
                      N, C, H, W, H2, W2,
                      tl_const,
                      C_CONST: tl.constexpr,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * H2 * W2
    mask = offs < total

    w2 = offs % W2
    tmp = offs // W2
    h2 = tmp % H2
    tmp = tmp // H2
    c = tmp % C
    n = tmp // C

    is_left = (w2 == 0)
    is_right = (w2 == (W2 - 1))
    is_top = (h2 == 0)
    is_bot = (h2 == (H2 - 1))
    is_boundary = is_left | is_right | is_top | is_bot

    w_in = w2 - 1
    h_in = h2 - 1
    x_off = (((n * C + c) * H + h_in) * W + w_in)
    inside = (~is_boundary) & mask
    val = tl.load(x_ptr + x_off, mask=inside, other=tl_const)
    val = tl.where(inside, val, tl_const)

    # channel-sum over the (N, H2, W2) position for the broadcast condition
    pos_off = ((n * H2 + h2) * W2 + w2)
    base = pos_off * C
    chan_sum = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for cc in tl.static_range(C_CONST):
        v = tl.load(x_ptr + (base + cc) * H * W + h_in * W + w_in,
                    mask=inside, other=tl_const)
        chan_sum += v

    cond = (chan_sum / C) > 0.5
    out = tl.where(cond, val * 2.0, val / 2.0)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad = nn.ConstantPad2d(pad_size, constant_value)
        self.where_condition = where_condition
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        padded = self.pad(x)
        out = torch.empty_like(padded)
        N, C, H2, W2 = padded.shape
        total = N * C * H2 * W2
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_where_kernel[grid](
            x, out,
            N, C, H2, W2, H2, W2,
            self.constant_value,
            C_CONST=C,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
