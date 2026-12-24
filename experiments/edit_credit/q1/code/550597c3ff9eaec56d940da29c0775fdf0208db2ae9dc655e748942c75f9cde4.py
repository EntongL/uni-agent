import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_exp(z):
    # tanh(z) = 1 - 2 / (exp(2z) + 1), computed in float32 for accuracy
    e = tl.exp(2.0 * z)
    return 1.0 - 2.0 / (e + 1.0)


@triton.jit
def _linear_tanh_linear_logical_and(
    x_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    out_ptr,
    M,
    K,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # out = logical_and( h > 0, h < 1 ) where h = tanh(x @ W1^T + b1) @ W2^T + b2
    # x: (M, K), W1: (N, K), b1: (N,), W2: (K, N), b2: (K,), out: (M, K)
    # BN is a constexpr power of two equal to N (64); the full intermediate GEMM is one tile.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_m = tl.cdiv(M, BM)
    num_k = tl.cdiv(K, BN)

    for tile in range(pid, num_m * num_k, npg):
        pid_m = tile // num_k
        pid_k = tile % num_k

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_k = pid_k * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_k = offs_k < K

        # hidden = tanh(x @ W1^T + b1): (BM, BN)  [BN == N]
        acc1 = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k0 = k0 + tl.arange(0, BK)
            mask_k0 = offs_k0 < K
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k0[None, :],
                mask=mask_m[:, None] & mask_k0[None, :],
                other=0.0,
            ).to(tl.float32)
            w1 = tl.load(
                w1_ptr + offs_k0[:, None] * BN + tl.arange(0, BN)[None, :],
                mask=mask_k0[:, None],
                other=0.0,
            ).to(tl.float32)
            acc1 += tl.dot(x, w1)
        bias1 = tl.load(b1_ptr + tl.arange(0, BN)).to(tl.float32)
        h = _tanh_exp(acc1 + bias1[None, :])

        # hmat = h @ W2^T + b2 : (BM, BN); W2 is (K, N) = (BN, BN) here
        w2 = tl.load(
            w2_ptr + offs_k[:, None] * BN + tl.arange(0, BN)[None, :],
            mask=mask_k[:, None],
            other=0.0,
        ).to(tl.float32)
        hmat = tl.dot(h, w2)
        bias2 = tl.load(b2_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        hmat = hmat + bias2[None, :]

        result = ((hmat > 0) & (hmat < 1)).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_m[:, None] * K + offs_k[None, :],
            result,
            mask=mask_m[:, None] & mask_k[None, :],
        )


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size
        self.w1 = nn.Parameter(torch.empty(intermediate_size, input_size, dtype=torch.float32))
        self.b1 = nn.Parameter(torch.empty(intermediate_size, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.empty(input_size, intermediate_size, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.empty(input_size, dtype=torch.float32))
        k1 = 1.0 / (input_size ** 0.5)
        torch.nn.init.uniform_(self.w1, -k1, k1)
        torch.nn.init.uniform_(self.b1, -k1, k1)
        k2 = 1.0 / (intermediate_size ** 0.5)
        torch.nn.init.uniform_(self.w2, -k2, k2)
        torch.nn.init.uniform_(self.b2, -k2, k2)

    def forward(self, x):
        K = x.shape[-1]
        N = self.intermediate_size
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        out = torch.empty((M, K), dtype=torch.bool, device=x.device)
        if M == 0 or N == 0 or K == 0:
            return out.reshape(x.shape)
        BM = 32
        BN = 64
        BK = 32
        grid = (256,)
        _linear_tanh_linear_logical_and[grid](
            x2d,
            self.w1,
            self.b1,
            self.w2,
            self.b2,
            out,
            M,
            K,
            N,
            BM=BM,
            BN=BN,
            BK=BK,
        )
        return out.reshape(x.shape)
