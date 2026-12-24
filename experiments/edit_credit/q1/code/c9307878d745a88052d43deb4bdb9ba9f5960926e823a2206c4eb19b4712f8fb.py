import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_all_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    width,
    IN_CH: tl.constexpr,
    K: tl.constexpr,
    OUT_CH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    b = tl.program_id(0)
    oc_block = tl.program_id(1)
    oc0 = oc_block * BLOCK_O
    oc_idx = oc0 + tl.arange(0, BLOCK_O)
    oc_mask = oc_idx < OUT_CH
    # load weight slices for each k: [BLOCK_O, IN_CH] each
    # weight layout: [OUT_CH, IN_CH, K]
    w0 = tl.load(weight_ptr + oc_idx[:, None] * IN_CH * K + tl.arange(0, IN_CH)[None, :] * K + 0)
    w1 = tl.load(weight_ptr + oc_idx[:, None] * IN_CH * K + tl.arange(0, IN_CH)[None, :] * K + 1)
    w2 = tl.load(weight_ptr + oc_idx[:, None] * IN_CH * K + tl.arange(0, IN_CH)[None, :] * K + 2)
    # bias
    bias = tl.load(bias_ptr + oc_idx)
    # iterate over width in blocks
    result = tl.zeros([BLOCK_O], dtype=tl.float32)
    for w0_pos in range(0, width, BLOCK_W):
        widx = w0_pos + tl.arange(0, BLOCK_W)
        # load x at current position: [IN_CH, BLOCK_W]
        xmask = (widx >= 0) & (widx < width)
        xv = tl.load(x_ptr + b * IN_CH * width + tl.arange(0, IN_CH)[:, None] * width + widx[None, :],
                     mask=xmask[None, :], other=0.)
        # load x shifted by 1: [IN_CH, BLOCK_W]
        shifted1 = widx - 1
        mask1 = (shifted1 >= 0) & (shifted1 < width)
        xs1 = tl.load(x_ptr + b * IN_CH * width + tl.arange(0, IN_CH)[:, None] * width + shifted1[None, :],
                      mask=mask1[None, :], other=0.)
        # load x shifted by 2: [IN_CH, BLOCK_W]
        shifted2 = widx - 2
        mask2 = (shifted2 >= 0) & (shifted2 < width)
        xs2 = tl.load(x_ptr + b * IN_CH * width + tl.arange(0, IN_CH)[:, None] * width + shifted2[None, :],
                      mask=mask2[None, :], other=0.)
        # w0: [BLOCK_O, IN_CH], xv: [IN_CH, BLOCK_W]
        # acc[oc, t] = sum_ic w0[oc, ic] * xv[ic, t]
        # w0[:, :, None] is [BLOCK_O, IN_CH, 1], xv[None, :, :] is [1, IN_CH, BLOCK_W]
        # product is [BLOCK_O, IN_CH, BLOCK_W], sum over axis=1 gives [BLOCK_O, BLOCK_W]
        acc = tl.sum(w0[:, :, None] * xv[None, :, :], axis=1)
        acc += tl.sum(w1[:, :, None] * xs1[None, :, :], axis=1)
        acc += tl.sum(w2[:, :, None] * xs2[None, :, :], axis=1)
        vals = acc + bias[:, None]
        nonzero = (vals != 0).to(tl.float32)
        result += tl.min(nonzero, axis=1)
    out_val = (result == width).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + b * OUT_CH + oc_idx, out_val, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv1d_layer = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        weight = self.conv1d_layer.weight
        bias = self.conv1d_layer.bias
        out = torch.empty(x.shape[0], self.out_channels, dtype=torch.bool, device=x.device)
        width = x.shape[2]
        BLOCK_W = 128
        BLOCK_O = 64
        grid = (x.shape[0], self.out_channels // BLOCK_O)
        _conv1d_all_kernel[grid](x, weight, bias, out, width,
                                 IN_CH=self.in_channels, K=self.kernel_size,
                                 OUT_CH=self.out_channels, BLOCK_W=BLOCK_W, BLOCK_O=BLOCK_O)
        return out
