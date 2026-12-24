import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Direct conv_transpose2d expressed as, for each output pixel (oh, ow):
#   out[n, co, oh, ow] = sum_{c, i, j} x[n, c, hi, wj] * W[co, c, i, j]
# where the contributing input pixel for kernel tap (i, j) is
#   hi = (oh + P - i) // S, wj = (ow + P - j) // S
# and the tap is only active when (oh + P - i) % S == 0, (ow + P - j) % S == 0
# and the input pixel is in-bounds. Out-of-bounds taps contribute 0.
#
# We build a per-output-pixel "im2col" of the gathered inputs, then do the
# per-output-channel matmul. All heavy compute (the gather-accumulation + the
# neg+bias epilogue) is in Triton; torch is used only to lay out contiguous
# tensors for the Triton pointer kernels.

@triton.jit
def _gather_patch_kernel(X_ptr, Pm_ptr,
                         H_in: tl.constexpr, W_in: tl.constexpr,
                         H_out: tl.constexpr, W_out: tl.constexpr,
                         K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
                         C_in: tl.constexpr, HW_in: tl.constexpr,
                         BLOCK: tl.constexpr):
    # Pm layout: [N, C_in, H_out, W_out, K*K] contiguous.
    # For each (n, ho, wo) and each kernel tap (i, j), gather the linear
    # input index lin = hi*W_in + wj (0 + masked) and store x[n, c, lin]
    # into Pm[n, c, ho, wo, i*K + j] for every channel c.
    n = tl.program_id(0)
    ho = tl.program_id(1)
    wo = tl.program_id(2)

    offs_ij = tl.arange(0, K * K)
    i = offs_ij // K
    j = offs_ij % K

    # input pixel coords for this output pixel + tap
    hi = (ho + P - i) // S
    wj = (wo + P - j) // S
    valid = ((ho + P - i) % S == 0) & ((wo + P - j) % S == 0)
    valid = valid & (hi >= 0) & (hi < H_in) & (wj >= 0) & (wj < W_in)
    lin = hi * W_in + wj
    lin = tl.where(valid, lin, 0)

    offs_c = tl.arange(0, BLOCK)
    for c_base in tl.range(0, C_in, BLOCK):
        c = c_base + offs_c
        xv = tl.load(X_ptr + n * C_in * HW_in + c * HW_in + lin[:, None].broadcast_to((K * K, BLOCK)).T)
        # xv shape (BLOCK, K*K) ; store into Pm[n, c, ho, wo, i*K+j]
        base = ((n * C_in + c) * H_out * W_out + ho * W_out + wo) * (K * K)
        tl.store(Pm_ptr + base + offs_ij[None, :], xv)


@triton.jit
def _out_matmul_kernel(Pm_ptr, W_ptr, B_ptr, OUT_ptr,
                       H_out: tl.constexpr, W_out: tl.constexpr,
                       C_in: tl.constexpr, C_out: tl.constexpr,
                       K2: tl.constexpr, HW_out: tl.constexpr,
                       BLOCK: tl.constexpr):
    # Pm layout: [N, C_in, H_out, W_out, K*K]
    # W layout:  [C_out, C_in, K*K]   (weight permuted/reshaped)
    # For each (n, ho, wo, co): OUT = -(sum_{c, ij} Pm[n,c,ho,wo,ij]*W[co,c,ij] + B[co])
    n = tl.program_id(0)
    pix = tl.program_id(1)  # ho*W_out + wo
    co = tl.program_id(2)

    offs_cij = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=Pm_ptr.dtype.element_ty)
    for c_base in tl.range(0, C_in * K2, BLOCK):
        cij = c_base + offs_cij
        c = cij // K2
        ij = cij % K2
        pidx = ((n * C_in + c) * HW_out + pix) * K2 + ij
        widx = (co * C_in + c) * K2 + ij
        a = tl.load(Pm_ptr + pidx)
        b = tl.load(W_ptr + widx)
        acc += a * b
    bias = tl.load(B_ptr + co)
    tl.store(OUT_ptr + (n * C_out + co) * HW_out + pix, -tl.sum(acc) - bias)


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
        conv = self.conv_transpose
        N, C_in, H_in, W_in = x.shape
        C_out = conv.out_channels
        K = conv.kernel_size[0]
        S = conv.stride[0]
        P = conv.padding[0]
        OP = conv.output_padding[0]
        H_out = (H_in - 1) * S - 2 * P + K + OP
        W_out = (W_in - 1) * S - 2 * P + K + OP
        dev = x.device
        dt = x.dtype
        K2 = K * K
        HW_in = H_in * W_in
        HW_out = H_out * W_out

        x_c = x.contiguous()

        # ---- gather input patches Pm[n, c, ho, wo, i*K+j] ----
        Pm = torch.empty((N, C_in, H_out, W_out, K2), device=dev, dtype=dt)
        BG = 128
        _gather_patch_kernel[(N, H_out, W_out)](
            x_c, Pm,
            H_in=H_in, W_in=W_in, H_out=H_out, W_out=W_out,
            K=K, S=S, P=P, C_in=C_in, HW_in=HW_in, BLOCK=BG,
        )

        # ---- weight window W[co, c, i*K+j] ----
        W = conv.weight.permute(1, 0, 2, 3).reshape(C_out, C_in, K2).contiguous()

        # ---- per-output-pixel per-channel accumulate + neg + bias ----
        out = torch.empty((N, C_out, H_out, W_out), device=dev, dtype=dt)
        BM = 128
        _out_matmul_kernel[(N, H_out * W_out, C_out)](
            Pm, W, conv.bias, out,
            H_out=H_out, W_out=W_out, C_in=C_in, C_out=C_out,
            K2=K2, HW_out=HW_out, BLOCK=BM,
        )
        return out
