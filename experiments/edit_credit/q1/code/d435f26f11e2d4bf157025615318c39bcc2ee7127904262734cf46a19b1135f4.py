import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Row-blocked matmul: out[m, n] = sum_k x[m, k] * w[n, k] + b[n]
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        kmask = (offs_k + k) < K
        x = tl.load(
            x_ptr + (offs_m[:, None] * K) + (offs_k[None, :] + k),
            mask=mask_m[:, None] & kmask[None, :], other=0.0,
        )
        w = tl.load(
            w_ptr + (offs_n[:, None] * K) + (offs_k[None, :] + k),
            mask=mask_n[:, None] & kmask[None, :], other=0.0,
        )
        acc += tl.dot(x, tl.trans(w))
    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]
    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + (offs_m[:, None] * N) + offs_n[None, :],
        out, mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _linear_singlerow_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BK: tl.constexpr,
):
    # Single-row (full-K, single tl.dot) matmul for high-precision GEMM.
    # out[m, n] = sum_k x[m, k] * w[n, k] + b[n]
    row = tl.program_id(0)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, BK)

    x = tl.load(x_ptr + row * K + offs_k, mask=offs_k < K, other=0.0)
    w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=(offs_k[None, :] < K), other=0.0)
    acc = tl.dot(x[None, :], tl.trans(w))
    b = tl.load(b_ptr + offs_n[None, :])
    acc += b
    tl.store(out_ptr + row * N + offs_n, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _sigmoid_kernel(
    x_ptr, out_ptr, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    y = tl.sigmoid(xf)
    tl.store(out_ptr + offs, y.to(x_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sigmoid_prod_kernel(
    x_ptr, out_ptr, N,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    y = tl.sigmoid(xf)
    # product over the row: sum of logs (stable, single transcendental per element)
    s = tl.sum(tl.log(y), axis=0)
    val = tl.exp(s)
    tl.store(out_ptr + row, val.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        M, K = x.shape
        hidden = self.fc1.weight.shape[0]
        out_size = self.fc2.weight.shape[0]

        # fc1: x @ W1^T + b1
        h1 = torch.empty((M, hidden), device=dev, dtype=x.dtype)
        BM, BN, BK = 32, 32, 32
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(hidden, BN),)
        _linear_kernel[grid1](
            x, self.fc1.weight, self.fc1.bias, h1,
            M, hidden, K, BM=BM, BN=BN, BK=BK,
        )

        # sigmoid(fc1)
        s1 = torch.empty((M, hidden), device=dev, dtype=x.dtype)
        numel1 = M * hidden
        grid2 = (triton.cdiv(numel1, 128),)
        _sigmoid_kernel[grid2](s1, s1, numel1, BLOCK=128)

        # fc2: s1 @ W2^T + b2 (single full-K dot per row for precision)
        h2 = torch.empty((M, out_size), device=dev, dtype=x.dtype)
        grid3 = (M,)
        _linear_singlerow_kernel[grid3](
            s1, self.fc2.weight, self.fc2.bias, h2,
            M, out_size, hidden, BK=triton.next_power_of_2(hidden),
        )

        # prod(sigmoid(fc2), dim=1)
        out = torch.empty((M,), device=dev, dtype=x.dtype)
        grid4 = (M,)
        _sigmoid_prod_kernel[grid4](h2, out, out_size, BLOCK=triton.next_power_of_2(out_size))

        return out
