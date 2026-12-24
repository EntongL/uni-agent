import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT2d_neg_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    C_in, C_out,
    H_in, W_in,
    K: tl.constexpr, S, P,
    H_out, W_out,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    n0 = pid_n * BN

    om = pid_m * BM + tl.arange(0, BM)
    on = tl.arange(0, BN)
    k = tl.arange(0, K)
    cj = tl.arange(0, 32)

    omv = (om >= 0) & (om < H_out * W_out)
    omc = tl.where(omv, om, 0)
    oh = omc // W_out
    ow = omc % W_out

    ih0 = (oh - P) // S
    iw0 = (ow - P) // S
    ihs = ih0 * S + P - K + 1
    iws = iw0 * S + P - K + 1

    ih = ihs[:, None] + k[None, :]
    iw = iws[:, None] + k[None, :]
    ih_in = (ih >= 0) & (ih < H_in)
    iw_in = (iw >= 0) & (iw < W_in)
    iok = ih_in & iw_in
    ihc = tl.where(ih_in, ih, 0)
    iwc = tl.where(iw_in, iw, 0)

    # window validity: pure function of (oh,ow) and (k,cj); independent of channel c
    kj = (k[None, :] + P) - cj[:, None]
    ko = (kj >= 0) & (kj < K) & ((n0 + on)[:, None] + cj[None, :] < C_out)
    kc = tl.where(ko, kj, 0)
    co = (n0 + on)[:, None] + cj[None, :]

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for c in range(0, C_in):
        xi_ptrs = X_ptr + (c * H_in * W_in + ihc * W_in + iwc)
        xit = tl.load(xi_ptrs, mask=iok, other=0.0)  # [BM, K]
        w_ptrs = W_ptr + ((c * C_out + co) * K * K + kc * K + kj)
        wtk = tl.load(w_ptrs, mask=ko, other=0.0)  # [K, BN]
        acc += tl.dot(xit, wtk)

    onc = n0 + on
    onv = (onc >= 0) & (onc < C_out)
    oncc = tl.where(onv, on, 0)
    b = tl.load(B_ptr + oncc, mask=onv, other=0.0)
    acc += b[None, :]
    acc = -acc

    out_ptrs = OUT_ptr + (om[:, None] * C_out + (n0 + on)[None, :])
    mstore = omv[:, None] & onv[None, :]
    tl.store(out_ptrs, acc, mask=mstore)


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

    def forward(self, x):
        xn = x.permute(0, 2, 3, 1).contiguous()
        N, C_in, H_in, W_in = x.shape
        C_out = self.conv_transpose.out_channels
        K = self.conv_transpose.kernel_size[0]
        S = self.conv_transpose.stride[0]
        P = self.conv_transpose.padding[0]
        OP = self.conv_transpose.output_padding[0]
        H_out = (H_in - 1) * S - 2 * P + K + OP
        W_out = (W_in - 1) * S - 2 * P + K + OP

        Wk = self.conv_transpose.weight.contiguous()
        bias = self.conv_transpose.bias

        out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=x.dtype)

        BM = 128
        BN = 32
        grid = (triton.cdiv(H_out * W_out, BM), triton.cdiv(C_out, BN))

        for n in range(N):
            _convT2d_neg_kernel[grid](
                xn[n], Wk, bias, out[n],
                C_in, C_out,
                H_in, W_in,
                K, S, P,
                H_out, W_out,
                BM, BN,
            )
        return out
