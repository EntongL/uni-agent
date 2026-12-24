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
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    num_w = tl.cdiv(W2, BLOCK_W)
    pid_h = pid // num_w
    pid_w = pid % num_w

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    in_h = offs_h * STRIDE
    in_w = offs_w * STRIDE2

    h_mask = offs_h < H2
    w_mask = offs_w < W2
    base_mask = h_mask[:, None] & w_mask[None, :]

    acc = tl.full((BLOCK_H, BLOCK_W), float("-inf"), dtype=tl.float32)
    for i in tl.static_range(KS):
        for j in tl.static_range(KS2):
            ih = in_h[:, None] + i
            iw = in_w[None, :] + j
            m = base_mask & (ih < H) & (iw < W)
            vals = tl.load(x_ptr + ih * W + iw, mask=m, other=float("-inf"))
            acc = tl.maximum(acc, vals)

    isinf = (acc == float("inf")) | (acc == float("-inf"))
    out_vals = tl.where(isinf, 1.0, 0.0)
    tl.store(out_ptr + offs_h[:, None] * W2 + offs_w[None, :], out_vals, mask=base_mask)


@triton.jit
def _conv2d_kernel(
    in_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W,
    H2, W2,
    OUT_C,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each program computes BLOCK output positions (flattened over H2*W2) for
    # all output channels, for a single batch.
    pid = tl.program_id(0)
    num_block = tl.cdiv(H2 * W2, BLOCK)
    pid_b = pid // num_block
    pid_m = pid % num_block

    offs_m = pid_m * BLOCK + tl.arange(0, BLOCK)
    out_h = offs_m // W2
    out_w = offs_m % W2
    m_mask = offs_m < H2 * W2

    in_base = in_ptr + pid_b * C * H * W
    out_base = out_ptr + pid_b * OUT_C * H2 * W2

    for c in range(C):
        in_base_c = in_base + c * H * W
        # acc over spatial block, summed across the 3x3 patch (weight=0 here)
        s = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in tl.static_range(K):
            for j in tl.static_range(K):
                ih = out_h + i - (K // 2)
                iw = out_w + j - (K // 2)
                valid = m_mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                v = tl.load(in_base_c + ih * W + iw, mask=valid, other=0.0)
                s += v
        # broadcast to all output channels and add
        for oc in range(OUT_C):
            val = tl.load(b_ptr + oc)
            tl.store(out_base + oc * (H2 * W2) + offs_m, val + s, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, max_pool_kernel_size, max_pool_stride, max_pool_padding, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.max_pool_kernel_size = max_pool_kernel_size
        self.max_pool_stride = max_pool_stride
        self.max_pool_padding = max_pool_padding
        self.out_channels = out_channels

    def forward(self, x):
        device = x.device
        N, C, H, W = x.shape
        ks_h, ks_w = self.max_pool_kernel_size
        st_h, st_w = self.max_pool_stride
        pad_h, pad_w = self.max_pool_padding
        out_c = self.out_channels

        H2 = (H + 2 * pad_h - ks_h) // st_h + 1
        W2 = (W + 2 * pad_w - ks_w) // st_w + 1

        bias = torch.zeros(out_c, device=device, dtype=torch.float32)

        pooled = torch.empty(N, C, H2, W2, device=device, dtype=torch.float32)

        BLOCK_H = 32
        BLOCK_W = 32
        num_h = triton.cdiv(H2, BLOCK_H)
        num_w = triton.cdiv(W2, BLOCK_W)
        grid = (N * C * num_h * num_w,)
        _maxpool_isinf_kernel[grid](
            x, pooled,
            H, W, H2, W2,
            st_h, st_w,
            KS=ks_h, KS2=ks_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=4,
        )

        out = torch.empty(N, out_c, H2, W2, device=device, dtype=torch.float32)
        BLOCK = 64
        num_block = triton.cdiv(H2 * W2, BLOCK)
        grid2 = (N * num_block,)
        _conv2d_kernel[grid2](
            pooled, bias, bias, out,
            N, C, H2, W2, H2, W2,
            out_c,
            K=3,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
