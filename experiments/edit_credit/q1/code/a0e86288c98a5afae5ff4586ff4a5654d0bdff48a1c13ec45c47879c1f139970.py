import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cos_2d(x_ptr, out_ptr, pad_l, pad_r, pad_val, W, OW,
                BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < OW
    valid = (offs >= pad_l) & (offs < pad_l + W)
    val = tl.load(x_ptr + r * W + (offs - pad_l), mask=valid & mask, other=pad_val)
    tl.store(out_ptr + r * OW + offs, tl.cos(val), mask=mask)


@triton.jit
def _pad_cos_gen(x_ptr, out_ptr, pad_l, pad_r, pad_val,
                 W, OW, ROWW, total,
                 BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    oc = offs % OW
    valid = (oc >= pad_l) & (oc < pad_l + W)
    val = tl.load(x_ptr + (offs // OW) * W + (oc - pad_l), mask=valid & mask, other=pad_val)
    tl.store(out_ptr + offs, tl.cos(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pad_l = int(padding_size[0])
        self.pad_r = int(padding_size[1])
        self.pad_val = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        W = x.shape[-1]
        OW = W + self.pad_l + self.pad_r
        BLOCK_SIZE = triton.next_power_of_2(OW)
        if x.ndim == 2:
            B = x.shape[0]
            out = torch.empty((B, OW), device=x.device, dtype=x.dtype)
            _pad_cos_2d[(B,)](x, out, self.pad_l, self.pad_r, self.pad_val,
                              W, OW, BLOCK_SIZE=BLOCK_SIZE)
        else:
            out = torch.empty(tuple(x.shape[:-1]) + (OW,), device=x.device, dtype=x.dtype)
            total = out.numel()
            _pad_cos_gen[(triton.cdiv(total, BLOCK_SIZE),)](
                x, out, self.pad_l, self.pad_r, self.pad_val,
                W, OW, W, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
