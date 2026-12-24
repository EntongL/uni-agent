import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                           W, OC, OW, K,
                           C: tl.constexpr,
                           BLOCK_OW: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_ow = tl.program_id(1)
    pid_oc = tl.program_id(2)
    n = pid_n
    oc = pid_oc

    ow0 = pid_ow * BLOCK_OW
    ow_off = ow0 + tl.arange(0, BLOCK_OW)
    ow_mask = ow_off < OW

    c_off = tl.arange(0, C)

    # acc shape [BLOCK_OW]
    acc = tl.zeros((BLOCK_OW,), dtype=tl.float32)
    for k in tl.range(0, K):
        # x_pos: [BLOCK_OW]
        x_pos = ow_off + k
        x_pos_mask = x_pos < W
        # x_tile: [C, BLOCK_OW], x[n, c, ow+k]
        x_idx = (c_off[:, None] * W) + x_pos[None, :]
        x_mask = x_pos_mask[None, :]
        x_tile = tl.load(x_ptr + n * C * W + x_idx,
                         mask=x_mask, other=0.0)  # [C, BLOCK_OW]
        # weight[oc, c, k]: scalar for each c
        # weight is [OC, C, K], index = oc * C * K + c * K + k
        w_idx = oc * C * K + c_off * K + k
        w_vals = tl.load(weight_ptr + w_idx)  # [C]
        # acc[ow] += sum_c w_vals[c] * x_tile[c, ow]
        acc += tl.sum(w_vals[:, None] * x_tile, axis=0)  # [BLOCK_OW]

    # add conv bias
    cb = tl.load(conv_bias_ptr + oc)
    acc += cb

    # maximum with self.bias[oc]
    b = tl.load(bias_ptr + oc)
    result = tl.maximum(acc, b)  # [BLOCK_OW]

    # store out[n, oc, ow]
    out_idx = n * OC * OW + oc * OW + ow_off
    tl.store(out_ptr + out_idx, result, mask=ow_mask)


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
        OW = W - K + 1  # conv output width (padding=0, stride=1)
        out = torch.empty((N, OC, OW), device=x.device, dtype=x.dtype)
        BLOCK_OW = 64
        grid = (N, (OW + BLOCK_OW - 1) // BLOCK_OW, OC)
        _conv1d_maximum_kernel[grid](
            x, weight, conv_bias, bias, out,
            W, OC, OW, K,
            C=C,
            BLOCK_OW=BLOCK_OW,
        )
        return out
