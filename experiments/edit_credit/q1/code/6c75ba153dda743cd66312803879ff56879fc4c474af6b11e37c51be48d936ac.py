import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_neg_kernel(
    X_ptr,            # (N, IC, H, W) contiguous
    W_ptr,            # (OC, IC, K, K) contiguous
    B_ptr,            # (OC,)
    OUT_ptr,          # (N, OC, OH, OW) contiguous, result = -convT(x)
    N, IC, H, W, OC, K,
    OH, OW,
    stride_xn, stride_xc, stride_xh, stride_xw,
    stride_wn, stride_wc, stride_wk,
    stride_on, stride_oc, stride_oh, stride_ow,
    BM: tl.constexpr, BN: tl.constexpr,
    BLOCK_IC: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)   # output row  o = oc*OH + oh
    pid_n = tl.program_id(1)   # spatial block (nb, ow)
    pid_b = tl.program_id(2)   # batch n

    oc = pid_m // OH
    oh = pid_m % OH

    nb = pid_n // OW
    ow = pid_n % OW

    n = pid_b

    oc_base = n * stride_on + oc * stride_oc + oh * stride_oh + ow * stride_ow

    m = tl.arange(0, BN)

    acc = tl.zeros((BN,), dtype=X_ptr.dtype.element_ty)

    for ic in tl.range(0, IC, BLOCK_IC):
        icb = ic + tl.arange(0, BLOCK_IC)
        for kk in tl.range(0, K, BLOCK_K):
            # input tile (BLOCK_K, BLOCK_IC)  [transposed: row=k, col=ic]
            in_h = (oh + 1) * 2 - kk - 1
            in_w = (ow + 1) * 2 - kk - 1
            row_in = tl.arange(0, BLOCK_K)
            col_in = tl.arange(0, BLOCK_IC)

            ih = in_h + row_in
            iw = in_w + row_in

            in_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (col_in < IC)

            # address of x[n, icb[col], ih[row], iw[row]]
            # = xn + col_in*stride_xc + (row_in*stride_xh) + iw*stride_xw
            base_x = X_ptr + n * stride_xn + icb[None, :] * stride_xc
            x_tile = tl.load(
                base_x + row_in[:, None] * stride_xh + iw[:, None] * stride_xw,
                mask=in_mask[:, None], other=0.0,
            )

            # weight tile (BLOCK_IC, BLOCK_K)  [row=ic, col=k]
            col_w = tl.arange(0, BLOCK_K)
            w_addr = W_ptr + oc * stride_wn + icb[:, None] * stride_wc \
                + kk * stride_wk + col_w[None, :] * stride_wk
            w_tile = tl.load(w_addr)

            # contribution to oc: sum over (ic,k) of x[k,ic]*w[ic,k]
            acc += tl.sum(x_tile * w_tile, axis=1)

    bias_val = tl.load(B_ptr + oc)
    out_val = -(bias_val + acc)

    out_mask = m < OC
    tl.store(OUT_ptr + oc_base + m * stride_oc, out_val, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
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

    def forward(self, x):
        N, IC, H, W = x.shape
        OC = self.conv_transpose.out_channels
        K = self.conv_transpose.kernel_size
        if isinstance(K, (tuple, list)):
            K = K[0]
        s = self.conv_transpose.stride
        if isinstance(s, (tuple, list)):
            s = s[0]
        p = self.conv_transpose.padding
        if isinstance(p, (tuple, list)):
            p = p[0]
        op = self.conv_transpose.output_padding
        if isinstance(op, (tuple, list)):
            op = op[0]

        OH = (H - 1) * s - 2 * p + K + op
        OW = (W - 1) * s - 2 * p + K + op

        x = x.contiguous()
        w = self.conv_transpose.weight.data.contiguous()
        b = self.conv_transpose.bias

        dtype = x.dtype
        out = torch.empty((N, OC, OH, OW), device=x.device, dtype=dtype)

        BN = triton.next_power_of_2(OC)
        BM = 1
        BLOCK_IC = 4
        BLOCK_K = 2
        if BN < 16:
            BN = 16

        def grid(meta):
            return (OC * OH, N * OW, N)

        _conv_transpose_neg_kernel[grid](
            x, w, b, out,
            N, IC, H, W, OC, K, OH, OW,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            w.stride(0), w.stride(1), w.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BM=BM, BN=BN, BLOCK_IC=BLOCK_IC, BLOCK_K=BLOCK_K,
        )
        return out


# Reference-compatible entry for standalone debugging (not used by evaluator).
if __name__ == "__main__":
    pass
