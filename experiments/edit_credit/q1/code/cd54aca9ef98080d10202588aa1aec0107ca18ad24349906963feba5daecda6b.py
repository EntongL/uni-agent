import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr,
                      N, S, H,
                      pad_left, pad_right,
                      pad_value,
                      BLOCK: tl.constexpr):
    # Reference: y = ConstantPad1d((pad_left, pad_right), pad_value)(x); out = stack([y, y])
    # ConstantPad1d pads the LAST dim of (N, S, H): y has shape (N, S, H_pad),
    #   H_pad = H + pad_left + pad_right, with
    #     y[i, s, h] = x[i, s, h - pad_left] if pad_left <= h < pad_left + H else pad_value
    # out has shape (2, N, S, H_pad): out[k, i, s, h] = y[i, s, h]
    # Each program handles one (k, i, s) row of H_pad feature elements.
    H_pad = H + pad_left + pad_right
    pid = tl.program_id(0)
    s = pid % S
    i = (pid // S) % N
    k = pid // (S * N)

    base = (k * N + i) * S * H_pad + s * H_pad
    offs = tl.arange(0, BLOCK)
    in_row = offs < H_pad

    # source feature offset = h - pad_left; valid when pad_left <= h < pad_left + H
    h0 = offs - pad_left
    m = in_row & (h0 >= 0) & (h0 < H)
    v = tl.load(x_ptr + (i * S + s) * H + h0, mask=m, other=pad_value)
    tl.store(out_ptr + base + offs, v, mask=in_row)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        N, S, H = x.shape
        H_pad = H + self.pad_left + self.pad_right
        out = torch.empty((2, N, S, H_pad), device=x.device, dtype=x.dtype)
        grid = (2 * N * S,)
        _pad_stack_kernel[grid](x, out, N, S, H,
                                self.pad_left, self.pad_right,
                                float(self.pad_value),
                                BLOCK=128)
        return out
