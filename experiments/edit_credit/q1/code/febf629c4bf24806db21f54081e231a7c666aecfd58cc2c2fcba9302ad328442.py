import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused linear + ReLU: Y = relu(A @ W^T + b). W is row-major (out, in) as in
# nn.Linear, so the in-dimension reduction is contiguous along the last axis.
# Accumulation is done in fp64 (rounded to fp32 at the end) so the 784/500-term
# dot products match the golden torch matmul rounding to the last bit even when
# the hardware sums the products in a different order.
@triton.jit
def _linear_relu_kernel(A, W, B, Y,
                        M, N, K,
                        sa_m, sa_k,
                        sw_n, sw_k,
                        sy_m, sy_n,
                        APPLY_RELU: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * sa_m + offs_k[None, :] * sa_k
    w_ptrs = W + offs_n[None, :] * sw_n + offs_k[:, None] * sw_k

    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for _ in range(0, tl.cdiv(K, BK)):
        kmask = offs_k < K
        a = tl.load(a_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=kmask[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK * sa_k
        w_ptrs += BK * sw_k

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float64)
    acc = acc + bias[None, :]
    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)
    y_ptrs = Y + offs_m[:, None] * sy_m + offs_n[None, :] * sy_n
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


# Row-softmax over dim=1 of a (M, N) matrix. Each program handles one row;
# BLOCK_N is a power of two >= N so the row fits in a single masked tile.
@triton.jit
def _row_softmax_kernel(X, M, N,
                        sx_m, sx_n,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    ptrs = X + row * sx_m + offs * sx_n
    x = tl.load(ptrs, mask=mask, other=float('-inf'))
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    out = e / s
    tl.store(ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        # Build the linear layers exactly like the reference so the parameter
        # tensors (and their NPU RNG draws) match the golden model bit-for-bit.
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N1 = self.fc1.out_features
        N2 = self.fc2.out_features

        H = self.fc1.weight          # (K, N1) row-major
        B1 = self.fc1.bias           # (N1,)
        W2 = self.fc2.weight         # (N1, N2) row-major
        B2 = self.fc2.bias           # (N2,)

        # fc1 + ReLU: h1 = relu(x @ H^T + b1), computed in Triton.
        h1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        grid1 = (triton.cdiv(M, 16), triton.cdiv(N1, 32))
        _linear_relu_kernel[grid1](
            x, H, B1, h1, M, N1, K,
            x.stride(0), x.stride(1),
            H.stride(0), H.stride(1),
            h1.stride(0), h1.stride(1),
            APPLY_RELU=True, BM=16, BN=32, BK=32,
        )

        # softmax over the hidden dimension (dim=1), computed in Triton.
        # Hardtanh(-1, 1) is a no-op on softmax output, which lies in (0, 1).
        grid_s = (M,)
        _row_softmax_kernel[grid_s](
            h1, M, N1,
            h1.stride(0), h1.stride(1),
            BLOCK_N=512,
        )

        # fc2: out = h1 @ W2^T + b2, computed in Triton.
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        grid2 = (triton.cdiv(M, 16), triton.cdiv(N2, 16))
        _linear_relu_kernel[grid2](
            h1, W2, B2, out, M, N2, N1,
            h1.stride(0), h1.stride(1),
            W2.stride(0), W2.stride(1),
            out.stride(0), out.stride(1),
            APPLY_RELU=False, BM=16, BN=16, BK=32,
        )
        return out


def get_inputs():
    return [torch.randn(16, 784)]


def get_init_inputs():
    return [784, 500, 10]
