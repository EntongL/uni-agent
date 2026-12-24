import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (matching torch.nn.SELU / nn.functional.selu)
ALPHA: tl.constexpr = 1.6732632423543772
SCALE: tl.constexpr = 1.0507009873554805


@triton.jit
def _fc1_selu_threshold(
    x_ptr,
    w1_ptr,
    b1_ptr,
    h_ptr,
    M,
    K,
    H,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    # hidden = relu( SELU(x @ W1^T + b1) ); x:(M,K), W1:(H,K), b1:(H,), h:(M,H)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_h = tl.cdiv(H, BH)

    for tile in range(pid, M * num_h, npg):
        pid_m = tile // num_h
        pid_h = tile % num_h

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_h = pid_h * BH + tl.arange(0, BH)
        mask_m = offs_m < M
        mask_h = offs_h < H

        acc = tl.zeros((BM, BH), dtype=tl.float32)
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
                mask=mask_h[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(x, tl.trans(w1))

        bias1 = tl.load(b1_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        acc = acc + bias1[None, :]
        # SELU
        s = tl.where(acc < 0, ALPHA * tl.exp(acc) - ALPHA, acc)
        s = SCALE * s
        # Threshold(0, 0) == relu
        s = tl.maximum(s, 0.0)

        tl.store(
            h_ptr + offs_m[:, None] * H + offs_h[None, :],
            s.to(h_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_h[None, :],
        )


@triton.jit
def _fc2(
    h_ptr,
    w2_ptr,
    b2_ptr,
    out_ptr,
    M,
    H,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BH: tl.constexpr,
):
    # out = h @ W2^T + b2 ; h:(M,H), W2:(N,H), b2:(N,), out:(M,N)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)

    for tile in range(pid, M * num_n, npg):
        pid_m = tile // num_n
        pid_n = tile % num_n

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for h0 in range(0, H, BH):
            offs_h = h0 + tl.arange(0, BH)
            mask_h = offs_h < H
            h = tl.load(
                h_ptr + offs_m[:, None] * H + offs_h[None, :],
                mask=mask_m[:, None] & mask_h[None, :],
                other=0.0,
            ).to(tl.float32)
            w2 = tl.load(
                w2_ptr + offs_n[:, None] * H + offs_h[None, :],
                mask=mask_n[:, None] & mask_h[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(h, tl.trans(w2))

        bias2 = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias2[None, :]

        out = acc.to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            out,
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
        if M == 0 or N == 0 or K == 0 or H == 0:
            return torch.empty((M, N), dtype=x.dtype, device=x.device)

        hidden = torch.empty((M, H), dtype=x.dtype, device=x.device)
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 32
        BH = 32
        BN = 32
        BK = 32
        grid = (256,)
        _fc1_selu_threshold[grid](
            x,
            self.fc1.weight,
            self.fc1.bias,
            hidden,
            M,
            K,
            H,
            BM=BM,
            BH=BH,
            BK=BK,
        )
        _fc2[grid](
            hidden,
            self.fc2.weight,
            self.fc2.bias,
            out,
            M,
            H,
            N,
            BM=BM,
            BN=BN,
            BH=BH,
        )
        return out
