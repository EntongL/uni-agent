import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C_in, H, W, H_out, W_out, C_out,
    kH, kW, pH, pW, stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    C_IN: tl.constexpr,
    C_OUT: tl.constexpr,
):
    # 3D grid: (m_tiles * n_tiles, N, C_out)
    pid_tile = tl.program_id(0)
    n_idx = tl.program_id(1)
    c_out_idx = tl.program_id(2)

    m_tiles = (H_out + BLOCK_M - 1) // BLOCK_M
    pid_m = pid_tile // m_tiles
    pid_n = pid_tile % m_tiles

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_idx = m_start + tl.arange(0, BLOCK_M)
    n_idx2 = n_start + tl.arange(0, BLOCK_N)

    m_mask = m_idx < H_out
    n_mask = n_idx2 < W_out

    # Use float64 accumulator to reduce cancellation error
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)

    for c_in in range(0, C_IN):
        for kh in range(0, kH):
            for kw in range(0, kW):
                im = m_idx * stride + (kh * stride) - pH
                in_ = n_idx2 * stride + (kw * stride) - pW
                imask_m = (im >= 0) & (im < H) & m_mask
                imask_n = (in_ >= 0) & (in_ < W) & n_mask
                imask = imask_m[:, None] & imask_n[None, :]
                base = ((n_idx * C_in + c_in) * H + im[:, None]) * W + in_[None, :]
                xval = tl.load(x_ptr + base, mask=imask, other=0.0)
                wbase = ((c_out_idx * C_in + c_in) * kH + kh) * kW + kw
                wval = tl.load(weight_ptr + wbase)
                acc += xval.to(tl.float64) * wval.to(tl.float64)

    bias_val = tl.load(bias_ptr + c_out_idx)
    acc += bias_val.to(tl.float64)

    obase = ((n_idx * C_out + c_out_idx) * H_out + m_idx[:, None]) * W_out + n_idx2[None, :]
    tl.store(out_ptr + obase, acc.to(tl.float32), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.stride = stride
        self.padding = tuple(padding)
        self.has_bias = bias
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, bias=bias,
        )

    def forward(self, x):
        # Compute log in PyTorch to match reference exactly, then conv2d in Triton
        log_x = torch.log(x)
        weight = self.conv2d.weight
        bias = self.conv2d.bias

        N, C_in, H, W = log_x.shape
        C_out = self.out_channels
        kH, kW = self.kernel_size
        pH, pW = self.padding
        stride = self.stride
        H_out = (H + 2 * pH - kH) // stride + 1
        W_out = (W + 2 * pW - kW) // stride + 1

        out = torch.empty((N, C_out, H_out, W_out), dtype=log_x.dtype, device=log_x.device)

        BLOCK_M = 64
        BLOCK_N = 64
        m_tiles = (H_out + BLOCK_M - 1) // BLOCK_M
        n_tiles = (W_out + BLOCK_N - 1) // BLOCK_N
        grid = (m_tiles * n_tiles, N, C_out)

        _conv2d_kernel[grid](
            log_x, weight, bias, out,
            N, C_in, H, W, H_out, W_out, C_out,
            kH, kW, pH, pW, stride,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            C_IN=C_in,
            C_OUT=C_out,
            num_warps=8,
        )
        return out
