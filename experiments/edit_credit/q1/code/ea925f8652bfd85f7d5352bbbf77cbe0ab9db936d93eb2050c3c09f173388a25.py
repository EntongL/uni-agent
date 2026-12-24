import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr,
                      N, S, H,
                      pad_left, pad_right,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // S
    s = pid % S

    base = (2 * i * S + s) * H

    # left padding region: [base, base + pad_left)
    offs_l = base + tl.arange(0, BLOCK)
    mask_l = offs_l < base + pad_left
    tl.store(out_ptr + offs_l, tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty), mask=mask_l)

    # right padding region: [base + (S + pad_left), base + (S + pad_left + pad_right))
    rstart = base + S + pad_left
    offs_r = rstart + tl.arange(0, BLOCK)
    mask_r = offs_r < rstart + pad_right
    tl.store(out_ptr + offs_r, tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty), mask=mask_r)

    # inner region: [base + pad_left, base + pad_left + S)
    inner_start = base + pad_left
    for o in range(0, S, BLOCK):
        offs = inner_start + o + tl.arange(0, BLOCK)
        m = o + tl.arange(0, BLOCK) < S
        v = tl.load(x_ptr + (i * S + s) * H + tl.arange(0, BLOCK), mask=m)
        tl.store(out_ptr + offs, v, mask=m)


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
        grid = (N * S,)
        _pad_stack_kernel[grid](x, out, N, S, H,
                                self.pad_left, self.pad_right,
                                BLOCK=128)
        return out
