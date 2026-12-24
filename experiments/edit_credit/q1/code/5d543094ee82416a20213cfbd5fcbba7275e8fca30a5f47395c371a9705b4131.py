import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_conv1d_bias_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, IC, OC, W, K, P, OUTB,
    N: tl.constexpr,
    BLOCK_IC: tl.constexpr,
):
    # x is laid out flat as (IC, W) per sample; out is (OUTB, OC, W) per oc.
    oc = tl.program_id(0)
    w = tl.arange(0, N)  # [N] == [IC, W] flat

    acc = tl.zeros((N,), dtype=tl.float32)

    for i0 in range(IC):
        for k2 in range(K):
            # zero-padded input index at output column w: src = w + k2 - P
            src = w + k2 - P
            valid = (src >= 0) & (src < W)
            # xv : [N]  (x[i0, src])
            xv = tl.load(x_ptr + i0 * W + src, mask=valid, other=0.0)
            xv = tl.erf(xv)
            # wv : [N]  (weight[oc, i0, k2])
            wv = tl.load(w_ptr + oc * IC * K + i0 * K + k2)
            acc += wv * xv

    biasv = tl.load(bias_ptr + oc)  # scalar
    acc += biasv

    # out[oc, w] = acc[w]  (same column w in (OUTB, OC, W))
    o = out_ptr + oc * W + w
    tl.store(o, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, IC, W = x.shape[0], x.shape[1], x.shape[2]
        OC = self.conv1d.out_channels
        K = self.conv1d.kernel_size[0]
        P = self.conv1d.padding[0]

        out = torch.empty_like(x)  # (B, OC, W) float32
        w2 = self.conv1d.weight  # (OC, IC, K) contiguous

        grid = (OC,)
        _erf_conv1d_bias_kernel[grid](
            x, w2, self.bias, out,
            B, IC, OC, W, K, P, B,
            N=IC * W,
            BLOCK_IC=IC,
        )
        return out
