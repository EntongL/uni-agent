import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    in_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W,
    H2, W2,
    OUT_C,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Computes a BLOCK_N x BLOCK_M patch of the output for a single batch.
    pid = tl.program_id(0)
    num_m = tl.cdiv(H2 * W2, BLOCK_M)
    num_n = tl.cdiv(OUT_C, BLOCK_N)
    pid_n = pid % num_n
    rest = pid // num_n
    pid_m = rest % num_m
    pid_b = rest // num_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    out_h = offs_m // W2
    out_w = offs_m % W2
    m_mask = offs_m < H2 * W2

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < OUT_C

    in_base = in_ptr + pid_b * C * H * W
    out_base = out_ptr + pid_b * OUT_C * H2 * W2

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for c in range(C):
        in_base_c = in_base + c * H * W
        w_base = w_ptr + c * (K * K)
        for i in tl.static_range(K):
            for j in tl.static_range(K):
                ih = out_h + i - (K // 2)
                iw = out_w + j - (K // 2)
                valid = m_mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                in_vals = tl.load(in_base_c + ih * W + iw, mask=valid, other=0.0)
                w_vals = tl.load(w_base + offs_n * (K * K) + i * K + j, mask=n_mask, other=0.0)
                acc += w_vals[:, None] * in_vals[None, :]

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[:, None]

    tl.store(
        out_base + offs_n[:, None] * (H2 * W2) + offs_m[None, :],
        acc,
        mask=n_mask[:, None] & m_mask[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, max_pool_kernel_size, max_pool_stride, max_pool_padding, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.max_pool_kernel_size = max_pool_kernel_size
        self.max_pool_stride = max_pool_stride
        self.max_pool_padding = max_pool_padding
        self.out_channels = out_channels
        # Mirror the reference so the conv weights/bias match exactly.
        self.max_pool = nn.MaxPool2d(
            kernel_size=max_pool_kernel_size,
            stride=max_pool_stride,
            padding=max_pool_padding,
        )
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        device = x.device
        N, C, H, W = x.shape

        # Intermediate (maxpool + isinf) in PyTorch so it matches the
        # reference exactly (bool isinf -> float 0/1).
        pooled = self.max_pool(x)
        feat = torch.isinf(pooled).float()
        feat = feat.contiguous()

        weight = self.conv.weight
        bias = self.conv.bias

        H2, W2 = feat.shape[2], feat.shape[3]
        total2 = H2 * W2
        out_c = self.out_channels

        out = torch.empty(N, out_c, H2, W2, device=device, dtype=torch.float32)
        BLOCK_M = 16
        BLOCK_N = 16
        num_m = triton.cdiv(total2, BLOCK_M)
        num_n = triton.cdiv(out_c, BLOCK_N)
        grid2 = (N * num_m * num_n,)
        _conv2d_kernel[grid2](
            feat, weight, bias, out,
            N, C, H2, W2, H2, W2,
            out_c,
            K=3,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=2,
        )
        return out
