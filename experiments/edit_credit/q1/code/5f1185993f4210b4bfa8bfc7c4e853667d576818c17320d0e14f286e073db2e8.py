import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_isinf_kernel(
    x_ptr, out_ptr,
    H, W,
    H2, W2,
    STRIDE, STRIDE2,
    KS: tl.constexpr,
    KS2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program handles BLOCK pooled output elements (flattened over H2*W2)
    # for a single (batch, channel) plane. Each element does KS*KS scalar loads.
    pid = tl.program_id(0)
    total = H2 * W2
    num_block = tl.cdiv(total, BLOCK)
    pid_b = pid // num_block
    pid_m = pid % num_block

    offs = pid_m * BLOCK + tl.arange(0, BLOCK)
    oh = offs // W2
    ow = offs % W2
    m = offs < total

    base = x_ptr + pid_b * H * W

    acc = tl.full((BLOCK,), float("-inf"), dtype=tl.float32)
    for i in tl.static_range(KS):
        for j in tl.static_range(KS2):
            ih = oh * STRIDE + i
            iw = ow * STRIDE2 + j
            valid = m & (ih < H) & (iw < W)
            v = tl.load(base + ih * W + iw, mask=valid, other=float("-inf"))
            acc = tl.maximum(acc, v)

    # torch.isinf: true when the value is +inf or -inf. Convert to 0/1 float.
    isinf = (acc == float("inf")) | (acc == float("-inf"))
    out_vals = tl.where(isinf, 1.0, 0.0)
    tl.store(out_ptr + pid_b * total + offs, out_vals, mask=m)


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
        # Conv2d(in_channels, out_channels, kernel_size=3, padding=1) parameters.
        # Registered as plain Parameters (not an nn.Conv2d module) so the
        # convolution itself is computed by the Triton kernel below.
        self.conv_weight = nn.Parameter(
            torch.empty(out_channels, in_channels, 3, 3, dtype=torch.float32)
        )
        self.conv_bias = nn.Parameter(torch.empty(out_channels, dtype=torch.float32))

    def forward(self, x):
        device = x.device
        N, C, H, W = x.shape

        ks_h, ks_w = self.max_pool_kernel_size
        st_h, st_w = self.max_pool_stride
        pad_h, pad_w = self.max_pool_padding
        out_c = self.out_channels

        H2 = (H + 2 * pad_h - ks_h) // st_h + 1
        W2 = (W + 2 * pad_w - ks_w) // st_w + 1
        total2 = H2 * W2

        weight = self.conv_weight
        bias = self.conv_bias

        pooled = torch.empty(N, C, H2, W2, device=device, dtype=torch.float32)
        BLOCK_P = 64
        num_block_p = triton.cdiv(total2, BLOCK_P)
        grid = (N * C * num_block_p,)
        _maxpool_isinf_kernel[grid](
            x, pooled,
            H, W, H2, W2,
            st_h, st_w,
            KS=ks_h, KS2=ks_w,
            BLOCK=BLOCK_P,
            num_warps=4,
        )

        out = torch.empty(N, out_c, H2, W2, device=device, dtype=torch.float32)
        BLOCK_M = 16
        BLOCK_N = 16
        num_m = triton.cdiv(total2, BLOCK_M)
        num_n = triton.cdiv(out_c, BLOCK_N)
        grid2 = (N * num_m * num_n,)
        _conv2d_kernel[grid2](
            pooled, weight, bias, out,
            N, C, H2, W2, H2, W2,
            out_c,
            K=3,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=2,
        )
        return out
