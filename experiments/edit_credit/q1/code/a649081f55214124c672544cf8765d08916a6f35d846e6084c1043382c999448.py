import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Transposed-conv (ConvTranspose2d) followed by elementwise negation, fused.
#
# This Ascend/Triton build stores a ConvTranspose2d weight as (Ci, Co, K, K)
# (in_channels first, out_channels second) and computes, in NCHW,
#     conv[n, co, oh, ow] = sum_ci sum_kh sum_kw x[n, ci, ih, iw] * w[ci, co, kh, kw] + b[co]
# where oh = ih*S + kh - P  <=>  ih = (oh + P - kh)//S   (and likewise for w),
# and the operator returns -conv.
#
# The kernel gathers, for every output tile, the (C_in * K * K) input taps that
# contribute to it and accumulates x * scalar_weight.  This is the same reduction
# as PyTorch's ConvTranspose2d; it is expressed directly with tl.load / tl.store.
@triton.jit
def _transpose2d_neg_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, C_out, H_in, W_in, H_out, W_out,
    K, S, P,
    HAS_BIAS,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    # Output plane (n, c_out, h_out, w_out) partitioned into tiles.
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask_h = offs_h < H_out
    mask_w = offs_w < W_out
    mask_hw = mask_h[:, None] & mask_w[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    for kc in tl.static_range(K * K):
        kh = kc // K
        kw = kc % K
        # ih = (oh + P - kh) // S, iw = (ow + P - kw) // S ; only defined when the
        # numerator is non-negative, and the tap must fall inside the input.
        nh = offs_h[:, None] + P - kh
        nw = offs_w[None, :] + P - kw
        cond = (nh >= 0) & (nw >= 0)
        safe_nh = tl.where(cond, nh, 0)
        safe_nw = tl.where(cond, nw, 0)
        ih = safe_nh // S
        iw = safe_nw // S
        valid = cond & (ih < H_in) & (iw < W_in) & mask_hw

        for ci in tl.static_range(C_in):
            # x[n, ci, ih, iw]
            xp = x_ptr + ((pid_n * C_in + ci) * H_in + ih) * W_in + iw
            xv = tl.load(xp, mask=valid, other=0.0)

            # w[ci, co, kh, kw]
            wp = w_ptr + ((ci * C_out + pid_c) * K + kh) * K + kw
            wt = tl.load(wp)

            acc += xv * wt

    if HAS_BIAS:
        bias = tl.load(b_ptr + pid_c)
        acc += bias

    # output = -conv_transpose(x)
    acc = -acc

    op = out_ptr + ((pid_n * C_out + pid_c) * H_out + offs_h[:, None]) * W_out + offs_w[None, :]
    tl.store(op, acc, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bool(bias)
        # This build stores ConvTranspose2d weights as (Ci, Co, K, K).
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        device = x.device
        x0 = x.contiguous()
        w = self.weight.contiguous()
        if self.has_bias:
            b = self.bias.contiguous()
        else:
            b = w  # dummy, never read

        N, C_in, H_in, W_in = x0.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        Opad = self.output_padding
        dtype = x0.dtype

        H_out = (H_in - 1) * S + (K - 2 * P) + Opad
        W_out = (W_in - 1) * S + (K - 2 * P) + Opad

        out = torch.empty((N, C_out, H_out, W_out), device=device, dtype=dtype)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (
            N,
            C_out,
            triton.cdiv(H_out, BLOCK_H),
            triton.cdiv(W_out, BLOCK_W),
        )
        _transpose2d_neg_kernel[grid](
            x0, w, b, out,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            K, S, P,
            self.has_bias,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
