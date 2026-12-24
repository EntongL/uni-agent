import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr,
                      N, S, H,
                      pad_left, pad_right,
                      BLOCK: tl.constexpr):
    # Each program handles one (k, i, s) row of H feature elements.
    # out[k, i, s, h] = x[i, s, h] if pad_left <= s < pad_left + S else pad_value
    S_pad = S + pad_left + pad_right
    pid = tl.program_id(0)
    s = pid % S_pad
    i = (pid // S_pad) % N
    k = pid // (S_pad * N)

    base = (k * N + i) * S_pad * H + s * H
    offs = tl.arange(0, BLOCK)

    # output feature offset h = s - pad_left; valid when pad_left <= s < pad_left + S
    h0 = s - pad_left
    m = (h0 >= 0) & (h0 < S) & (offs < H)
    v = tl.load(x_ptr + (i * S + h0) * H + offs, mask=m)
    tl.store(out_ptr + base + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        N, S, H = x.shape
        S_pad = S + self.pad_left + self.pad_right
        out = torch.empty((2, N, S_pad, H), device=x.device, dtype=x.dtype)
        grid = (2 * N * S_pad,)
        _pad_stack_kernel[grid](x, out, N, S, H,
                                self.pad_left, self.pad_right,
                                BLOCK=128)
        return out
