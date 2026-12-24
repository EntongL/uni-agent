import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_glu_remainder_kernel(
    x_ptr, w_ptr, b_ptr, mod_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, w)
        x_ptrs += BK
        w_ptrs += BK * K

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # GLU: split into two halves of N/2 each.
    # The linear output has 2*out_features columns.
    # First half (gate) = columns [0, N/2), second half (value) = [N/2, N).
    # We compute the full linear output here; GLU combines gate and value.
    # Since each program handles a BN-wide slice of the full 2*out_features,
    # we need both halves. Handle by computing within this tile.
    half = N // 2
    # Determine if this tile is in the gate half or value half.
    # gate = sigmoid(gate) * value
    # We'll compute the result for the output columns [0, out_features).
    # out_features = N // 2
    # For a tile in the gate half (pid_n < half//BN): result = sigmoid(acc) * value
    # For a tile in the value half: not directly stored; we store gate half only.
    # Simpler: store the full linear output to a temp, then a second kernel does GLU+remainder.
    # But to keep it one kernel, we compute both halves per program.
    # Actually simplest correct approach: this kernel writes the full linear output.
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], acc,
             mask=m_mask[:, None])


@triton.jit
def _glu_remainder_kernel(
    lin_ptr, mod_ptr, out_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # lin is (M, N) where N = 2*out_features
    # out is (M, N//2)
    half = N // 2
    pid = tl.program_id(0)
    num_n = half // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    gate = tl.load(lin_ptr + (offs_m[:, None] * N) + offs_n[None, :],
                   mask=m_mask[:, None], other=0.0)
    value = tl.load(lin_ptr + (offs_m[:, None] * N) + (half + offs_n)[None, :],
                    mask=m_mask[:, None], other=0.0)

    result = tl.sigmoid(gate) * value

    mod = tl.load(mod_ptr + offs_n)
    result = tl.math.fmod(result, mod[None, :])
    # torch.remainder: result - mod * floor(result / mod)
    # fmod differs in sign for negatives; use remainder formula
    q = tl.floor(result / mod[None, :])
    result = result - q * mod[None, :]

    tl.store(out_ptr + (offs_m[:, None] * half) + offs_n[None, :], result,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, modulation_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features * 2)
        self.modulation = nn.Parameter(torch.randn(modulation_shape))

    def forward(self, x):
        w = self.linear.weight  # (2*out, in)
        b = self.linear.bias    # (2*out,)
        mod = self.modulation   # (out,)

        M = x.shape[0]
        N = self.out_features * 2
        K = self.in_features
        half = self.out_features

        lin = torch.empty((M, N), device=x.device, dtype=torch.float32)
        out = torch.empty((M, half), device=x.device, dtype=torch.float32)

        BM, BN, BK = 64, 64, 32
        grid1 = ((M // BM) * (N // BN),)
        _linear_glu_remainder_kernel[grid1](
            x, w, b, mod, lin, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )

        BM2, BN2 = 64, 64
        grid2 = ((M // BM2) * (half // BN2),)
        _glu_remainder_kernel[grid2](
            lin, mod, out, M, N,
            BM=BM2, BN=BN2,
        )
        return out
