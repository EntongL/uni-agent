import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_fma_kernel(X, W, B, OUT, M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       GROUP_M: tl.constexpr, APPLY_RELU: tl.constexpr):
    # nn.Linear: OUT[m, n] = sum_k X[m, k] * W[n, k] + B[n], with W of shape (N, K).
    # Explicit fp32 FMA reduction (no tl.dot) so it runs at full fp32 precision on the NPU.
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W + (offs_n[:, None] * K) + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        b = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        acc += a * b
        x_ptrs += BK
        w_ptrs += BK

    bvec = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bvec[None, :]

    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    out_ptrs = OUT + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _linear_row_kernel(X, W, B, OUT, M, N: tl.constexpr, K, BLOCK_K: tl.constexpr):
    # One program per output row m; for each of the N outputs, reduce the K-length
    # dot product with a deterministic fp32 FMA over power-of-two tiles.
    row = tl.program_id(0)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        mask_k = (k0 + offs_k) < K
        a = tl.load(X + row * K + k0 + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        b = tl.load(W + offs_n[:, None] * K + k0 + offs_k[None, :],
                    mask=mask_k[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(a[None, :] * b, 1)

    bvec = tl.load(B + offs_n).to(tl.float32)
    acc += bvec
    tl.store(OUT + row * N + offs_n, acc.to(OUT.dtype.element_ty))


@triton.jit
def _softmax_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    # Row-wise softmax along dim=1.
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x = tl.load(X + row * N + offs_n, mask=mask_n, other=-float('inf')).to(tl.float32)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    y = e / s
    tl.store(OUT + row * N + offs_n, y.to(OUT.dtype.element_ty), mask=mask_n)


@triton.jit
def _hardtanh_kernel(X, OUT, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    y = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        N1 = self.hidden_size
        N2 = self.num_classes
        dev = x.device

        x2 = x.to(torch.float32).contiguous()

        h = torch.empty((M, N1), dtype=torch.float32, device=dev)
        _linear_fma_kernel[(triton.cdiv(M, 16) * triton.cdiv(N1, 16),)](
            x2, self.fc1.weight, self.fc1.bias, h, M, N1, K,
            BM=16, BN=16, BK=16, GROUP_M=8, APPLY_RELU=True, num_warps=4)

        s = torch.empty((M, N1), dtype=torch.float32, device=dev)
        _softmax_kernel[(M,)](h, s, M, N1, BLOCK_N=triton.next_power_of_2(N1), num_warps=4)

        ht = torch.empty((M, N1), dtype=torch.float32, device=dev)
        n1 = M * N1
        _hardtanh_kernel[(triton.cdiv(n1, 256),)](s, ht, n1, BLOCK=256, num_warps=4)

        out = torch.empty((M, N2), dtype=x.dtype, device=dev)
        _linear_row_kernel[(M,)](ht, self.fc2.weight, self.fc2.bias, out,
                                 M, N2, N1, BLOCK_K=16, num_warps=4)
        return out
