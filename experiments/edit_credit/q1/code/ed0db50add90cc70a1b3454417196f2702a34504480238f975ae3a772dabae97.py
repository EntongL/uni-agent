import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: fc1 = x @ W1.T + b1, then ReLU
#   x: (M, K), W1: (H, K), b1: (H,)  ->  h: (M, H)
#   Each program computes one output element h[m, n] as an explicit fp32
#   dot product (elementwise multiply + fp32 accumulate), which reproduces
#   the NPU fp32 linear numerics far more closely than a matrix-core dot.
# ---------------------------------------------------------------------------
@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, h_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_hm, stride_hn,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0)
    n = tl.program_id(1)

    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for start in range(0, K, BLOCK_K):
        k = start + offs_k
        mask = k < K
        xv = tl.load(x_ptr + m * stride_xm + k * stride_xk, mask=mask, other=0.0)
        wv = tl.load(w_ptr + n * stride_wn + k * stride_wk, mask=mask, other=0.0)
        acc += xv * wv
    dot = tl.sum(acc, axis=0)
    bias = tl.load(b_ptr + n)
    val = tl.maximum(dot + bias, 0.0)  # ReLU
    tl.store(h_ptr + m * stride_hm + n * stride_hn, val)


# ---------------------------------------------------------------------------
# Kernel 2: row-wise Softmax + Hardtanh over h (M, H), then fc2 = t @ W2.T + b2
#   h: (M, H), W2: (C, H), b2: (C,)  ->  out: (M, C)
#   Each program handles one row m: computes the softmax+hardtanh over the
#   hidden dim, then each of the C output elements as an fp32 dot product.
# ---------------------------------------------------------------------------
@triton.jit
def _softmax_hardtanh_linear_kernel(
    h_ptr, w_ptr, b_ptr, out_ptr,
    M, H, C,
    stride_hm, stride_hn,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    m = tl.program_id(0)

    offs_h = tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    h = tl.load(h_ptr + m * stride_hm + offs_h * stride_hn, mask=h_mask, other=0.0)
    h = h.to(tl.float32)

    # softmax over the row
    mmax = tl.max(h, axis=0)
    e = tl.exp(h - mmax)
    denom = tl.sum(e, axis=0)
    s = e / denom

    # hardtanh (default min_val=-1, max_val=1)
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)

    # fc2: out[m, c] = sum_h s[m, h] * W2[c, h] + b2[c]  (fp32 dot products)
    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C
    w_ptrs = w_ptr + offs_c[:, None] * stride_wn + offs_h[None, :] * stride_wk
    w = tl.load(w_ptrs, mask=c_mask[:, None] & h_mask[None, :], other=0.0)
    acc = tl.sum(w * s[None, :], axis=1)
    bias = tl.load(b_ptr + offs_c, mask=c_mask, other=0.0)
    acc = acc + bias

    out_ptrs = out_ptr + m * stride_om + offs_c * stride_on
    tl.store(out_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        h = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BLOCK_K = 128
        grid1 = (M, H)
        _linear_relu_kernel[grid1](
            x, w1, b1, h,
            M, H, K,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            h.stride(0), h.stride(1),
            BLOCK_K=BLOCK_K,
        )

        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_C = triton.next_power_of_2(C)
        grid2 = (M,)
        _softmax_hardtanh_linear_kernel[grid2](
            h, w2, b2, out,
            M, H, C,
            h.stride(0), h.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_H=BLOCK_H, BLOCK_C=BLOCK_C,
        )

        return out
