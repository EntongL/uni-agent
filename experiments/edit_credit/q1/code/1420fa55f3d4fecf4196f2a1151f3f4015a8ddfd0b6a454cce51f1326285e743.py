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
    CIN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    n0 = pid_n * BN

    om = pid_m * BM + tl.arange(0, BM)
    on = tl.arange(0, BN)
    k = tl.arange(0, K)
    cin = tl.arange(0, CIN)

    omv = (om >= 0) & (om < H_out * W_out)
    omc = tl.where(omv, om, 0)
    oh = omc // W_out
    ow = omc % W_out

    ih0 = (oh - P) // S
    iw0 = (ow - P) // S
    ihs = ih0 * S + P - K + 1
    iws = iw0 * S + P - K + 1

    # input-window gather [K, CIN, BM], all dims >= 16
    ik = k[:, None, None] + ihs[None, None, :]
    jk = k[:, None, None] + iws[None, None, :]
    cinb = cin[None, :, None]
    ok = (ik >= 0) & (ik < H_in) & (jk >= 0) & (jk < W_in)
    ikl = tl.where(ok, ik, 0)
    jkl = tl.where(ok, jk, 0)
    xin = tl.load(X_ptr + (cinb * H_in * W_in + ikl * W_in + jkl), mask=ok, other=0.0)

    # weight gather [K, CIN, BN]
    kk = k[:, None, None]
    cinb2 = cin[None, :, None]
    onb = (n0 + on)[None, None, :]
    co = onb + kk + P
    cok = (co >= 0) & (co < C_out)
    col = tl.where(cok, co, 0)
    wgt = tl.load(W_ptr + ((cinb2 * C_out + col) * K * K + kk * K + kk),
                  mask=cok, other=0.0)

    # acc[m,n] = sum_{k,c} xin[k,c,m] * wgt[k,c,n]
    acc = tl.sum(xin * tl.trans(wgt, 0, 2), 0)

    onv = (on >= 0) & (on < C_out)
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
        CIN = 16
        grid = (triton.cdiv(H_out * W_out, BM), triton.cdiv(C_out, BN))

        for n in range(N):
            _convT2d_neg_kernel[grid](
                xn[n], Wk, bias, out[n],
                C_in, C_out,
                H_in, W_in,
                K, S, P,
                H_out, W_out,
                CIN, BM, BN,
            )
        return out
