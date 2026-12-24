import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_conv1d_bias_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    IC, OC, W, K, P,
    BLOCK_OC: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # one program per (batch, output-channel, width-tile)
    b = tl.program_id(0)
    oc = tl.program_id(1)
    wb = tl.program_id(2)

    oc_off = tl.arange(0, BLOCK_OC)             # [BLOCK_OC]
    w = wb * BLOCK_W + tl.arange(0, BLOCK_W)    # [BLOCK_W]

    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=tl.float32)

    for i in range(IC):
        for k2 in range(K):
            # zero-padded input index at output column w: src = w + k2 - P
            src = w + k2 - P
            valid = (src >= 0) & (src < W)
            # full 2-D loads, no broadcast, no reshape
            xv = tl.load(x_ptr + b * IC * W + i * W + src[None, :],
                         mask=valid[None, :], other=0.0)      # [BLOCK_OC, BLOCK_W]
            xv = tl.erf(xv)
            wv = tl.load(w_ptr + oc_off * IC * K + i * K + k2)  # [BLOCK_OC]
            # exact per-output-column contraction
            acc += wv[:, None] * xv

    biasv = tl.load(bias_ptr + oc)  # scalar
    acc += biasv

    o = out_ptr + b * OC * W + oc * W + w
    tl.store(o, acc, mask=(w < W))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        IC, W = x.shape[1], x.shape[2]
        OC = self.conv1d.out_channels
        K = self.conv1d.kernel_size[0]
        P = self.conv1d.padding[0]

        out = torch.empty_like(x)  # (B, OC, W) float32
        w2 = self.conv1d.weight  # (OC, IC, K) contiguous

        grid = (x.shape[0], OC, (W + 31) // 32)
        _erf_conv1d_bias_kernel[grid](
            x, w2, self.bias, out,
            IC, OC, W, K, P,
            BLOCK_OC=OC, BLOCK_W=32,
        )
        return out
