import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (matching torch.nn.SELU / nn.functional.selu)
ALPHA: tl.constexpr = 1.6732632423543772
SCALE: tl.constexpr = 1.0507009873554805


@triton.jit
def _fc1_selu_threshold(x_ptr, w1_ptr, b1_ptr, hidden_ptr,
                        M, K,
                        H: tl.constexpr,
                        BM: tl.constexpr, BK: tl.constexpr):
    # hidden[m,h] = relu( SELU( x[m,:] @ W1[h,:]^T + b1[h] ) )
    # x: (M, K), W1: (H, K), b1: (H,), hidden: (M, H)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_m = tl.cdiv(M, BM)

    for tile in range(pid, num_m, npg):
        offs_m = tile * BM + tl.arange(0, BM)
        mask_m = offs_m < M
        offs_h = tl.arange(0, H)

        acc = tl.zeros((BM, H), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < K
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w1 = tl.load(
                w1_ptr + offs_h[:, None] * K + offs_k[None, :],
                mask=mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(x, tl.trans(w1))

        bias1 = tl.load(b1_ptr + offs_h).to(tl.float32)
        acc = acc + bias1[None, :]

        # SELU(z) = scale * (alpha*exp(z) - alpha) if z < 0 else scale * z
        s = tl.where(acc < 0, ALPHA * tl.exp(acc) - ALPHA, acc)
        s = SCALE * s
        # Threshold(0, 0) == relu
        s = tl.maximum(s, 0.0)

        tl.store(
            hidden_ptr + offs_m[:, None] * H + offs_h[None, :],
            s,
            mask=mask_m[:, None],
        )


@triton.jit
def _fc2(hidden_ptr, w2_ptr, b2_ptr, out_ptr,
         M,
         H: tl.constexpr, N: tl.constexpr,
         BM: tl.constexpr, BN: tl.constexpr):
    # out[m,n] = hidden[m,:] @ W2[n,:]^T + b2[n]
    # hidden: (M, H), W2: (N, H), b2: (N,), out: (M, N)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)

    for tile in range(pid, num_m * num_n, npg):
        pid_m = tile // num_n
        pid_n = tile % num_n
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N
        offs_h = tl.arange(0, H)

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        h_tile = tl.load(
            hidden_ptr + offs_m[:, None] * H + offs_h[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        w2 = tl.load(
            w2_ptr + offs_n[:, None] * H + offs_h[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(h_tile, tl.trans(w2))

        bias2 = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias2[None, :]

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
        out = torch.empty((M, N), dtype=x.dtype, device=dev)
        if M == 0 or N == 0 or K == 0 or H == 0:
            return out

        hidden = torch.empty((M, H), dtype=x.dtype, device=dev)

        BM1 = 32
        BK = 32
        grid1 = (256,)
        _fc1_selu_threshold[grid1](
            x, self.fc1.weight, self.fc1.bias, hidden,
            M, K,
            H=H, BM=BM1, BK=BK,
        )

        BM2 = 32
        BN = 16
        grid2 = (256,)
        _fc2[grid2](
            hidden, self.fc2.weight, self.fc2.bias, out,
            M,
            H=H, N=N, BM=BM2, BN=BN,
        )
        return out
