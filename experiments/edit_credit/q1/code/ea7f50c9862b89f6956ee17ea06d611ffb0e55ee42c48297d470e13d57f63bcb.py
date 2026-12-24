import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                           N, C, W, OC, K,
                           BLOCK_W: tl.constexpr, BLOCK_OC: tl.constexpr):
    pid_w = tl.program_id(0)
    pid_oc = tl.program_id(1)
    w0 = pid_w * BLOCK_W
    w_off = w0 + tl.arange(0, BLOCK_W)
    w_mask = w_off < W

    oc0 = pid_oc * BLOCK_OC
    oc_off = oc0 + tl.arange(0, BLOCK_OC)
    oc_mask = oc_off < OC

    # acc shape [BLOCK_OC, BLOCK_W]
    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=tl.float32)
    for k in tl.range(0, K):
        # weight[oc, 0, k] : oc varies
        w_idx = oc_off * K + k
        w_vals = tl.load(weight_ptr + w_idx, mask=oc_mask, other=0.0)  # [BLOCK_OC]
        # x[n, c, w0 + k + w_off] for all n, c
        # load x tile [C, BLOCK_W] at position w0+k
        c_off = tl.arange(0, C)
        x_pos = w0 + k + tl.arange(0, BLOCK_W)
        x_mask = (c_off[:, None] < C) & (x_pos[None, :] < W)
        # x is [N, C, W]; we need sum over n and c
        # loop over n
        for n in tl.range(0, N):
            x_tile = tl.load(x_ptr + (n * C + c_off) * W + x_pos,
                             mask=x_mask, other=0.0)  # [C, BLOCK_W]
            # sum over c: x_tile [C, BLOCK_W] -> [BLOCK_W]
            x_sum = tl.sum(x_tile, axis=0)  # [BLOCK_W]
            # acc[oc, w] += w_vals[oc] * x_sum[w]
            acc += w_vals[:, None] * x_sum[None, :]

    # add conv bias
    cb = tl.load(conv_bias_ptr + oc_off, mask=oc_mask, other=0.0)  # [BLOCK_OC]
    acc += cb[:, None]

    # maximum with self.bias [OC, 1]
    b = tl.load(bias_ptr + oc_off, mask=oc_mask, other=0.0)  # [BLOCK_OC]
    result = tl.maximum(acc, b[:, None])

    # store out[n, oc, w] for all n
    out_mask = oc_mask[:, None] & w_mask[None, :]
    for n in tl.range(0, N):
        tl.store(out_ptr + (n * OC + oc_off) * W + w_off,
                 result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.conv.weight
        conv_bias = self.conv.bias
        bias = self.bias
        N, C, W = x.shape
        OC = weight.shape[0]
        K = weight.shape[2]
        out = torch.empty((N, OC, W), device=x.device, dtype=x.dtype)
        BLOCK_W = 64
        BLOCK_OC = 16
        grid = (W // BLOCK_W, OC // BLOCK_OC)
        _conv1d_maximum_kernel[grid](
            x, weight, conv_bias, bias, out,
            N, C, W, OC, K,
            BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
        )
        return out
