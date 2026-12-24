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
    # load weight [BLOCK_O, IN_CH, K]
    w = tl.load(weight_ptr + oc_idx[:, None, None] * IN_CH * K
                + tl.arange(0, IN_CH)[None, :, None] * K
                + tl.arange(0, K)[None, None, :])
    # bias
    bias = tl.load(bias_ptr + oc_idx)
    # iterate over width in blocks
    result = tl.zeros([BLOCK_O], dtype=tl.float32)
    for w0 in range(0, width, BLOCK_W):
        widx = w0 + tl.arange(0, BLOCK_W)
        # load x for this block: [IN_CH, BLOCK_W]
        xmask = (widx >= 0) & (widx < width)
        xv = tl.load(x_ptr + b * IN_CH * width + tl.arange(0, IN_CH)[:, None] * width + widx[None, :],
                     mask=xmask[None, :], other=0.)
        # compute conv: for each output position t, sum over k of w[oc, ic, k] * x[ic, t-k]
        # We need x[ic, t-k] for k in [0, K). Since K is small (3), we can handle shifts.
        # acc[oc, t] = sum_ic sum_k w[oc, ic, k] * x[ic, t - k]
        # For each k, we need x shifted by k.
        # x_shifted_k[ic, t] = x[ic, t - k]
        # We can compute this by loading x at positions widx - k
        acc = tl.zeros([BLOCK_O, BLOCK_W], dtype=tl.float32)
        # k=0
        xs0 = xv
        acc += tl.sum(w[:, 0, None] * xs0[None, :, :], axis=1)
        # k=1
        shifted1 = widx - 1
        mask1 = (shifted1 >= 0) & (shifted1 < width)
        xs1 = tl.load(x_ptr + b * IN_CH * width + tl.arange(0, IN_CH)[:, None] * width + shifted1[None, :],
                      mask=mask1[None, :], other=0.)
        acc += tl.sum(w[:, 1, None] * xs1[None, :, :], axis=1)
        # k=2
        shifted2 = widx - 2
        mask2 = (shifted2 >= 0) & (shifted2 < width)
        xs2 = tl.load(x_ptr + b * IN_CH * width + tl.arange(0, IN_CH)[:, None] * width + shifted2[None, :],
                      mask=mask2[None, :], other=0.)
        acc += tl.sum(w[:, 2, None] * xs2[None, :, :], axis=1)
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
