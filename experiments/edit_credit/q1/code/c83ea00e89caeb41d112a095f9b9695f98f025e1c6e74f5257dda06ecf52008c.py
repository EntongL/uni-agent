import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(
    x_ptr, out_ptr,
    B, C, H, W,          # input spatial/channel/batch dims
    OB, OC, OH, OW,      # output dims (= input + 2 each)
    pad_value,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles a tile of the flattened output tensor.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    total = OB * OC * OH * OW
    mask = offs < total

    # Decompose linear output index into (ob, oc, oh, ow)
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp = tmp // OH
    oc = tmp % OC
    ob = tmp // OC

    # Interior check: all four output coords in [1, dim]
    interior = (ob >= 1) & (ob < OB - 1) & \
               (oc >= 1) & (oc < OC - 1) & \
               (oh >= 1) & (oh < OH - 1) & \
               (ow >= 1) & (ow < OW - 1)

    # Input coords (subtract the leading pad offset of 1)
    ib = ob - 1
    ic = oc - 1
    ih = oh - 1
    iw = ow - 1

    # Linear input index into x (shape B, C, H, W)
    in_lin = ((ib * C + ic) * H + ih) * W + iw

    # Gather interior values; guard OOB reads with mask
    safe_in_lin = tl.where(interior & mask, in_lin, 0)
    xv = tl.load(x_ptr + safe_in_lin, mask=interior & mask, other=0.0)
    ev = tl.exp(xv)

    val = tl.where(interior, ev, tl.full((), pad_value, dtype=xv.dtype))
    val = tl.where(mask, val, 0.0)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        OB, OC, OH, OW = B + 2, C + 2, H + 2, W + 2
        out = torch.empty((OB, OC, OH, OW), device=x.device, dtype=x.dtype)

        total = OB * OC * OH * OW
        BLOCK_SIZE = 1024
        nprog = triton.cdiv(total, BLOCK_SIZE)
        _exp_pad_kernel[(nprog,)](
            x, out,
            B, C, H, W,
            OB, OC, OH, OW,
            self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
