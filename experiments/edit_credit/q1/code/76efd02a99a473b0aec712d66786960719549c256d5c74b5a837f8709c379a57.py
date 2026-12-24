import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused ConvTranspose2d + bias + neg.
#
# ConvTranspose2d semantics (matching torch.nn.functional.conv_transpose2d):
#   OH = H_in * S + OP + 2*P - K
#   for each input (n, ic, h, w) and weight tap (kh, kw):
#       oh = h*S + kh - P
#       ow = w*S + kw - P
#       if in-bounds: out[n, oc, oh, ow] += sum_ic x[n,ic,h,w] * w[oc,ic,kh,kw]
#   out[n, oc, :, :] += b[oc]
#   final = -out
#
# With S=2, K=4, P=1 the tap lattice has no self-overlap, so at most one input
# tile contributes to any given output pixel; tl.atomic_add accumulates correctly
# without a race.  The kernels write -value (neg folded in).


@triton.jit
def _convT_neg_kernel(
    x_ptr, w_ptr, out_ptr,
    N, IC, OC, H, W, OH, OW,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
    BH, BW,
    BLOCK_IC: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_bw = tl.program_id(2)
    pid_ic = tl.program_id(3)
    pid_oc = tl.program_id(4)

    oc_base = pid_oc * BLOCK_OC
    ic_base = pid_ic * BLOCK_IC

    bh = pid_bh * BH + tl.arange(0, BH)
    bw = pid_bw * BW + tl.arange(0, BW)
    icv = ic_base + tl.arange(0, BLOCK_IC)

    x2d = tl.load(x_ptr + (pid_n * IC + icv[:, None]) * H * W + bh[None, :] * W + bw[None, :])

    for kh in tl.static_range(K):
        for kw in tl.static_range(K):
            oh = bh * S + kh - P
            ow = bw * S + kw - P
            inb = (oh >= 0) & (oh < OH) & (ow >= 0) & (ow < OW)

            ocv = oc_base + tl.arange(0, BLOCK_OC)
            w2d = tl.load(w_ptr + (ocv[:, None] * IC + icv[None, :]) * K * K + kh * K + kw)

            contrib = tl.sum(w2d[:, :, None] * x2d[None, :, :], axis=1)  # [BLOCK_OC,BH,BW]

            oc3 = ocv[:, None, None]
            oh3 = oh[None, :, None]
            ow3 = ow[None, None, :]
            offs = ((pid_n * OC + oc3) * OH + oh3) * OW + ow3
            mask3 = inb[None, :, :]
            tl.atomic_add(out_ptr + offs, -contrib, mask=mask3)


@triton.jit
def _bias_neg_kernel(
    b_ptr, out_ptr,
    N, OC, OH, OW,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
    BH, BW,
    BLOCK_OC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_bw = tl.program_id(2)
    pid_oc = tl.program_id(3)

    oc_base = pid_oc * BLOCK_OC
    ocv = oc_base + tl.arange(0, BLOCK_OC)
    bias = tl.load(b_ptr + ocv)[:, None, None]  # [BLOCK_OC,1,1]

    bh = pid_bh * BH + tl.arange(0, BH)
    bw = pid_bw * BW + tl.arange(0, BW)

    for kh in tl.static_range(K):
        for kw in tl.static_range(K):
            oh = bh * S + kh - P
            ow = bw * S + kw - P
            inb = (oh >= 0) & (oh < OH) & (ow >= 0) & (ow < OW)
            oc3 = ocv[:, None, None]
            oh3 = oh[None, :, None]
            ow3 = ow[None, None, :]
            offs = ((pid_n * OC + oc3) * OH + oh3) * OW + ow3
            mask3 = inb[None, :, :]
            tl.atomic_add(out_ptr + offs, -bias, mask=mask3)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )
        self._cfg = (in_channels, out_channels, kernel_size, stride, padding,
                     output_padding, bias)

    def forward(self, x):
        IC, OC, K, S, P, OP, has_bias = self._cfg
        N = x.shape[0]
        H = x.shape[2]
        W = x.shape[3]
        OH = H * S + OP + 2 * P - K
        OW = W * S + OP + 2 * P - K
        dtype = x.dtype
        dev = x.device

        out = torch.empty((N, OC, OH, OW), dtype=dtype, device=dev)
        w = self.conv_transpose.weight
        b = self.conv_transpose.bias

        BH = 16
        BW = 16
        BLOCK_IC = 32
        BLOCK_OC = 16

        n_bh = (H + BH - 1) // BH
        n_bw = (W + BW - 1) // BW
        n_ic = (IC + BLOCK_IC - 1) // BLOCK_IC
        n_oc = (OC + BLOCK_OC - 1) // BLOCK_OC

        if has_bias:
            _bias_neg_kernel[grid=(N, n_bh, n_bw, n_oc)](
                b, out, N, OC, OH, OW,
                K, S, P, BH, BW,
                BLOCK_OC=BLOCK_OC,
            )

        grid = (N, n_bh, n_bw, n_ic, n_oc)
        _convT_neg_kernel[grid](
            x, w, out,
            N, IC, OC, H, W, OH, OW,
            K, S, P, BH, BW,
            BLOCK_IC=BLOCK_IC, BLOCK_OC=BLOCK_OC,
        )
        return out
