import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_unfold_kernel(
    x_ptr, out_ptr,
    C, H, W,
    kH, kW,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    H_out, W_out,
    N,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_n = tl.program_id(2)

    c0 = pid_c * BLOCK_C
    k0 = pid_k * BLOCK_K
    n0 = pid_n * BLOCK_N

    c_off = c0 + tl.arange(0, BLOCK_C)
    k_off = k0 + tl.arange(0, BLOCK_K)
    n_off = n0 + tl.arange(0, BLOCK_N)

    # decompose global n = b * (H_out*W_out) + n_local
    b = n_off // (H_out * W_out)
    n_local = n_off % (H_out * W_out)

    # decompose kernel index k = c * kH * kW + kh * kW + kw
    c_in = k_off // (kH * kW)
    rem = k_off % (kH * kW)
    kh = rem // kW
    kw = rem % kW

    # decompose output spatial index n_local = h_out * W_out + w_out
    h_out = n_local // W_out
    w_out = n_local % W_out

    # source coordinates in the padded input
    src_h = h_out * stride_h - pad_h + kh * dil_h
    src_w = w_out * stride_w - pad_w + kw * dil_w

    # full channel index for the input
    full_c = c_off + c_in

    # in-bounds for the input read; out-of-bounds (padding) reads 0 -> tanh(0)=0
    valid = (b < N) & (full_c < C) & (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    # input is contiguous (N, C, H, W); per-batch offset
    in_idx = b * (C * H * W) + full_c * (H * W) + src_h * W + src_w
    x = tl.load(x_ptr + in_idx, mask=valid, other=0.0)
    y = tl.math.tanh(x)

    # output is contiguous (N, C*kH*kW, H_out*W_out); per-batch offset
    out_idx = b * (C * kH * kW * H_out * W_out) + k_off * (H_out * W_out) + n_local
    # always store (padding positions become tanh(0)=0); only guard batch/channel bounds
    store_mask = (b < N) & (full_c < C)
    tl.store(out_ptr + out_idx, y, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels: int, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        kH = kW = self.kernel_size
        sh = sw = self.stride
        ph = pw = self.padding
        dh = dw = self.dilation

        H_out = (H + 2 * ph - dh * (kH - 1) - 1) // sh + 1
        W_out = (W + 2 * pw - dw * (kW - 1) - 1) // sw + 1

        out = torch.empty((N, C * kH * kW, H_out * W_out), dtype=x.dtype, device=x.device)

        BLOCK_C = 1
        BLOCK_K = 1
        BLOCK_N = 128

        grid = (C, C * kH * kW, triton.cdiv(N * H_out * W_out, BLOCK_N))
        _tanh_unfold_kernel[grid](
            x, out,
            C, H, W,
            kH, kW,
            sh, sw,
            ph, pw,
            dh, dw,
            H_out, W_out,
            N,
            BLOCK_C=BLOCK_C,
            BLOCK_K=BLOCK_K,
            BLOCK_N=BLOCK_N,
        )

        return out.contiguous()
