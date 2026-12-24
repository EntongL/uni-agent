import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                           W, OC, OW, K,
                           C: tl.constexpr,
                           BLOCK_OW: tl.constexpr, BLOCK_OC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_ow = tl.program_id(1)
    pid_oc = tl.program_id(2)
    n = pid_n

    ow0 = pid_ow * BLOCK_OW
    ow_off = ow0 + tl.arange(0, BLOCK_OW)
    ow_mask = ow_off < OW

    oc0 = pid_oc * BLOCK_OC
    oc_off = oc0 + tl.arange(0, BLOCK_OC)
    oc_mask = oc_off < OC

    c_off = tl.arange(0, C)

    # acc shape [BLOCK_OC, BLOCK_OW]
    acc = tl.zeros((BLOCK_OC, BLOCK_OW), dtype=tl.float32)
    for k in tl.range(0, K):
        # x_pos: [BLOCK_OW]
        x_pos = ow_off + k
        # x_tile: [C, BLOCK_OW], x[n, c, ow+k]
        x_idx = (c_off[:, None] * W) + x_pos[None, :]
        x_tile = tl.load(x_ptr + n * C * W + x_idx,
                         mask=c_off[:, None] < C, other=0.0)  # [C, BLOCK_OW]
        # weight[oc, c, k]: shape [BLOCK_OC, C]
        # weight is [OC, C, K], index = oc * C * K + c * K + k
        w_idx = (oc_off[:, None] * C + c_off[None, :]) * K + k
        w_tile = tl.load(weight_ptr + w_idx,
                         mask=oc_mask[:, None], other=0.0)  # [BLOCK_OC, C]
        # acc[oc, ow] += sum_c w_tile[oc, c] * x_tile[c, ow]
        # w_tile: [BLOCK_OC, C], x_tile: [C, BLOCK_OW]
        # result: [BLOCK_OC, BLOCK_OW]
        acc += tl.sum(w_tile[:, :, None] * x_tile[None, :, :], axis=1)

    # add conv bias
    cb = tl.load(conv_bias_ptr + oc_off, mask=oc_mask, other=0.0)
    acc += cb[:, None]

    # maximum with self.bias [OC, 1]
    b = tl.load(bias_ptr + oc_off, mask=oc_mask, other=0.0)
    result = tl.maximum(acc, b[:, None])  # [BLOCK_OC, BLOCK_OW]

    # store out[n, oc, ow]
    out_idx = (oc_off[:, None] * OW) + ow_off[None, :]
    out_mask = oc_mask[:, None] & ow_mask[None, :]
    tl.store(out_ptr + n * OC * OW + out_idx,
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
        OW = W - K + 1  # conv output width (padding=0, stride=1)
        out = torch.empty((N, OC, OW), device=x.device, dtype=x.dtype)
        BLOCK_OW = 64
        BLOCK_OC = 16
        grid = (N, (OW + BLOCK_OW - 1) // BLOCK_OW, OC // BLOCK_OC)
        _conv1d_maximum_kernel[grid](
            x, weight, conv_bias, bias, out,
            W, OC, OW, K,
            C=C,
            BLOCK_OW=BLOCK_OW, BLOCK_OC=BLOCK_OC,
        )
        return out
