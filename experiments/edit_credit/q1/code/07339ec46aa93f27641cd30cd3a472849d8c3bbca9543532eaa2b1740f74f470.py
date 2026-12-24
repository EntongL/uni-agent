import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_sigmoid_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # out[m, n] = sigmoid( isnan(x[m, n]) )  where isnan is treated as 0/1.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    isnan = tl.math.isnan(v)
    x = isnan.to(tl.float32)
    s = tl.sigmoid(x)
    tl.store(out_ptr + row * N + offs, s, mask=mask)


@triton.jit
def _linear_sigmoid_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M,
    K,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # out[m, n] = sigmoid( sum_k x[m,k] * w[n,k] + b[n] )
    # x: (M, K) row-major, w: (N, K) row-major, b: (N,), out: (M, N) float32
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[None, :] * K + offs_k[:, None],
            mask=mask_n[None, :] & mask_k[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(x, w)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    s = tl.sigmoid(acc)
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        s,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _linear_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M,
    K,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # out[m, n] = sum_k x[m,k] * w[n,k] + b[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[None, :] * K + offs_k[:, None],
            mask=mask_n[None, :] & mask_k[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(x, w)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        O = self.output_size
        dev = x.device
        f32 = torch.float32

        a1 = torch.empty((M, K), dtype=f32, device=dev)
        a2 = torch.empty((M, H), dtype=f32, device=dev)
        out = torch.empty((M, O), dtype=f32, device=dev)
        if M == 0 or K == 0 or H == 0 or O == 0:
            return out

        BM = 32
        BN = 32
        BK = 32

        # a1 = sigmoid(isnan(x))
        BLOCK = triton.next_power_of_2(K)
        _isnan_sigmoid_kernel[(M,)](
            x,
            a1,
            K,
            BLOCK=BLOCK,
            num_warps=4,
        )

        # a2 = sigmoid(fc1(a1))
        grid1 = (triton.cdiv(M, BM), triton.cdiv(H, BN))
        _linear_sigmoid_kernel[grid1](
            a1,
            self.fc1.weight,
            self.fc1.bias,
            a2,
            M,
            K,
            H,
            BM=BM,
            BN=BN,
            BK=BK,
            num_warps=4,
        )

        # out = fc2(a2)
        grid2 = (triton.cdiv(M, BM), triton.cdiv(O, BN))
        _linear_kernel[grid2](
            a2,
            self.fc2.weight,
            self.fc2.bias,
            out,
            M,
            H,
            O,
            BM=BM,
            BN=BN,
            BK=BK,
            num_warps=4,
        )
        return out
