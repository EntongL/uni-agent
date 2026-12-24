import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (matching torch.nn.SELU / nn.functional.selu)
ALPHA: tl.constexpr = 1.6732632423543772
SCALE: tl.constexpr = 1.0507009873554805


@triton.jit
def _gemm_relu_selu(x_ptr, w_ptr, b_ptr, out_ptr,
                    M, K,
                    N: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = relu( SELU( x @ W^T + b ) )
    # x: (M, K) row-major, W: (N, K) row-major (nn.Linear weight), b: (N,)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)

    for tile in range(pid, tl.cdiv(M, BM) * num_n, npg):
        pid_m = tile // num_n
        pid_n = tile % num_n
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < K
            a = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(a, tl.trans(w))

        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

        # SELU(z) = scale * (alpha*exp(z) - alpha) if z < 0 else scale * z
        s = tl.where(acc < 0, ALPHA * tl.exp(acc) - ALPHA, acc)
        s = SCALE * s
        # Threshold(0, 0) == relu
        s = tl.maximum(s, 0.0)

        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            s.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


@triton.jit
def _gemm(h_ptr, w_ptr, b_ptr, out_ptr,
          M, K,
          N: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = h @ W^T + b
    # h: (M, K) row-major, W: (N, K) row-major (nn.Linear weight), b: (N,)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)

    for tile in range(pid, tl.cdiv(M, BM) * num_n, npg):
        pid_m = tile // num_n
        pid_n = tile % num_n
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < K
            a = tl.load(
                h_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(a, tl.trans(w))

        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M, K = x.shape
        H = self.fc1.out_features
        N = self.fc2.out_features
        dev = x.device
        dtype = x.dtype

        hidden = torch.empty((M, H), dtype=dtype, device=dev)
        out = torch.empty((M, N), dtype=dtype, device=dev)
        if M == 0 or H == 0 or N == 0 or K == 0:
            return out

        grid = (256,)
        _gemm_relu_selu[grid](
            x, self.fc1.weight, self.fc1.bias, hidden,
            M, K, N=H, BM=32, BN=16, BK=32,
        )
        _gemm[grid](
            hidden, self.fc2.weight, self.fc2.bias, out,
            M, H, N=N, BM=32, BN=16, BK=32,
        )
        return out
