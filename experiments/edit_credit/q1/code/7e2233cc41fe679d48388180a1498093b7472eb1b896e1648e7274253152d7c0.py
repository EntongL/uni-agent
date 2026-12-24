import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: y = x @ W1^T + b1, then ReLU, then row-Softmax, then Hardtanh.
#   x   : (M, K)   W1 : (N, K)   b1 : (N,)
#   y   : (M, N)
# Each program computes one row (M) and the full row of N (BLOCK_N padded), so
# the whole row is available for the row-wise softmax. K is constexpr; the
# reduction over K is done explicitly with tl.sum (no tl.dot constraints).
# ---------------------------------------------------------------------------
@triton.jit
def _fused_fc1_relu_softmax_hardtanh_kernel(
    x_ptr, w1_ptr, b1_ptr, y_ptr,
    M, N,
    stride_xm, stride_xk,
    stride_w1n, stride_w1k,
    stride_ym, stride_yn,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, K)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    x_row = tl.load(x_ptr + row * stride_xm + k * stride_xk)
    w = tl.load(w1_ptr + offs_n[:, None] * stride_w1n + k[None, :] * stride_w1k,
                mask=n_mask[:, None], other=0.0)

    # row dot: z[n] = sum_k w[n, k] * x[k]
    z = tl.sum(w * x_row[None, :], axis=1).to(tl.float32)
    b = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    z = z + b

    # ReLU
    z = tl.maximum(z, 0.0)

    # row-Softmax over the full N (masked positions get -inf)
    z = tl.where(n_mask, z, float("-inf"))
    zmax = tl.max(z, axis=0)
    e = tl.exp(z - zmax)
    e = tl.where(n_mask, e, 0.0)
    s = tl.sum(e, axis=0)
    p = e / s

    # Hardtanh (default threshold [-1, 1])
    p = tl.clamp(p, -1.0, 1.0)

    tl.store(y_ptr + row * stride_ym + offs_n * stride_yn, p.to(y_ptr.dtype.element_ty),
             mask=n_mask)


# ---------------------------------------------------------------------------
# Kernel 2: out = x @ W2^T + b2   (small GEMM, N2 = 10)
# ---------------------------------------------------------------------------
@triton.jit
def _fc2_kernel(
    x_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N2,
    stride_xm, stride_xk,
    stride_w2n, stride_w2k,
    stride_om, stride_on,
    K2: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, K2)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N2

    x_row = tl.load(x_ptr + row * stride_xm + k * stride_xk)
    w = tl.load(w2_ptr + offs_n[:, None] * stride_w2n + k[None, :] * stride_w2k,
                mask=n_mask[:, None], other=0.0)

    z = tl.sum(w * x_row[None, :], axis=1).to(tl.float32)
    b = tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    z = z + b

    tl.store(out_ptr + row * stride_om + offs_n * stride_on, z.to(out_ptr.element_ty),
             mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.hidden_size
        N2 = self.num_classes
        dev = x.device

        w1 = self.fc1.weight            # (N, K)
        b1 = self.fc1.bias              # (N,)
        w2 = self.fc2.weight            # (N2, N)
        b2 = self.fc2.bias              # (N2,)

        y = torch.empty((M, N), device=dev, dtype=x.dtype)
        out = torch.empty((M, N2), device=dev, dtype=x.dtype)

        _fused_fc1_relu_softmax_hardtanh_kernel[(M,)](
            x, w1, b1, y,
            M, N,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            y.stride(0), y.stride(1),
            K=K,
            BLOCK_N=triton.next_power_of_2(N),
        )
        _fc2_kernel[(M,)](
            y, w2, b2, out,
            M, N2,
            y.stride(0), y.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            K2=N,
            BLOCK_N=triton.next_power_of_2(N2),
        )
        return out
