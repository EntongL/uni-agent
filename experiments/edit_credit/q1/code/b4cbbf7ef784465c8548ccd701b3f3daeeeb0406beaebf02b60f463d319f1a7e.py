import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, HW, H, W,
                        BLOCK_HW: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    w = tl.arange(0, BLOCK_W)
    mask_row = row < HW
    mask = mask_row[:, None]
    offs = row[:, None] * W + w[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf')).to(tl.float32)
    m = tl.max(x, axis=1)
    e = tl.exp(x - m[:, None])
    denom = tl.sum(e, axis=1)
    s = e / denom[:, None]
    y = tl.exp(s)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        HW = B * H
        out = torch.empty_like(x)
        BLOCK_W = triton.next_power_of_2(W)
        BLOCK_HW = 64
        _softmax_exp_kernel[(triton.cdiv(HW, BLOCK_HW),)](
            x, out, HW, H, W, BLOCK_HW=BLOCK_HW, BLOCK_W=BLOCK_W)
        return out
