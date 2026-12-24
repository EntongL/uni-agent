import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(
    x_ptr, out_ptr,
    C, HW,
    upper,
    CB: tl.constexpr,
    BN: tl.constexpr,
):
    b = tl.program_id(0)
    nchunk = tl.program_id(1)

    c_idx = tl.arange(0, CB)
    e_idx = tl.arange(0, BN)
    base_e = nchunk * BN

    # element linear index within (H*W) plane for this batch
    elem = base_e + e_idx
    emask = elem < HW

    # x[b, c, e] at ((b*C + c)*HW + e); c axis strided by HW, e contiguous -> coalesced along e
    plane_base = (b * C) * HW
    offs = plane_base + c_idx[:, None] * HW + elem[None, :]
    mask = (c_idx[:, None] < C) & emask[None, :]

    vals = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    vals = tl.minimum(tl.maximum(vals, 0.0), upper)

    # argmax over channel axis 0, first occurrence on ties
    maxval = tl.max(vals, 0)  # (BN,)
    is_max = (vals == maxval[None, :]) & (c_idx[:, None] < C)
    big = tl.where(is_max, c_idx[:, None].to(tl.float32), float('inf'))
    smallest_c = tl.min(big, 0)  # (BN,)

    # out[b, e] at b*HW + e
    out_offs = b * HW + elem
    tl.store(out_ptr + out_offs, smallest_c.to(tl.int64), mask=emask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, relu6_threshold):
        super().__init__()
        self.num_channels = num_channels
        self.relu6_threshold = float(relu6_threshold)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), device=x.device, dtype=torch.int64)

        CB = triton.next_power_of_2(C)
        BN = 1024
        nchunk = triton.cdiv(HW, BN)

        grid = (B, nchunk)
        _relu6_argmax_kernel[grid](
            x, out,
            C, HW,
            self.relu6_threshold,
            CB=CB, BN=BN,
        )
        return out
