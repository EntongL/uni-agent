import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: y = x @ W1^T + b1, then ReLU, then row-Softmax, then Hardtanh.
#   x   : (M, K)   W1 : (N, K)   b1 : (N,)
#   y   : (M, N)
# One program per row (M). The GEMM row is computed with tl.dot (NPU GEMM,
# same hardware path as nn.Linear) in small K-tiles; the full row of N is then
# available for the row-wise softmax.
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
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_N, 1), dtype=tl.float32)
    for kb in range(0, K, BLOCK_K):
        k = kb + offs_k
        k_mask = k < K
        x_row = tl.load(x_ptr + row * stride_xm + k * stride_xk,
                        mask=k_mask, other=0.0).to(tl.float32)
        x_2d = tl.reshape(x_row, (BLOCK_K, 1))
        w = tl.load(w1_ptr + offs_n[:, None] * stride_w1n + k[None, :] * stride_w1k,
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc = tl.dot(w, x_2d, acc)

    b = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    z = tl.reshape(acc, (BLOCK_N,)) + b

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

    tl.store(y_ptr + row * stride_ym + offs_n * stride_yn, p.to(tl.float32),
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
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N2
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_N, 1), dtype=tl.float32)
    for kb in range(0, K2, BLOCK_K):
        k = kb + offs_k
        k_mask = k < K2
        x_row = tl.load(x_ptr + row * stride_xm + k * stride_xk,
                        mask=k_mask, other=0.0).to(tl.float32)
        x_2d = tl.reshape(x_row, (BLOCK_K, 1))
        w = tl.load(w2_ptr + offs_n[:, None] * stride_w2n + k[None, :] * stride_w2k,
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc = tl.dot(w, x_2d, acc)

    b = tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    z = tl.reshape(acc, (BLOCK_N,)) + b

    tl.store(out_ptr + row * stride_om + offs_n * stride_on, z.to(tl.float32),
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
            BLOCK_N=256,
            BLOCK_K=64,
        )
        _fc2_kernel[(M,)](
            y, w2, b2, out,
            M, N2,
            y.stride(0), y.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            K2=N,
            BLOCK_N=triton.next_power_of_2(N2),
            BLOCK_K=64,
        )
        return out
