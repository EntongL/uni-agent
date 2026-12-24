import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_glu_kernel(
    x_ptr, y_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: [M, K], y: [K, K] -> t = x @ y : [M, K]
    # out = t @ w.T + b, then GLU: split into two halves of N/2
    # w: [N, K] (linear weight), b: [N]
    # N = hidden_size * 2
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M

    # t = x @ y  (M x K)
    # x: [M, K], y: [K, K]
    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    y_ptrs = y_ptr + (offs_k[:, None] * K) + offs_k[None, :]

    t = tl.zeros((BM, BK), dtype=tl.float32)
    for k in range(0, K, BK):
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        y_tile = tl.load(y_ptrs)
        t += tl.dot(x_tile, y_tile)
        x_ptrs += BK
        y_ptrs += BK * K

    # Now t is [M, K] (the intermediate). Compute out = t @ w.T + b
    # w: [N, K], so w.T is [K, N]
    # offs_n indexes into N
    w_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        w_tile = tl.load(w_ptrs)
        acc += tl.dot(t, w_tile)
        w_ptrs += BK

    # add bias
    b_val = tl.load(b_ptr + offs_n)
    acc += b_val[None, :]

    # GLU: out = first_half * sigmoid(first_half) ... actually GLU splits
    # the N dim into two halves: a = out[:, :N/2], b_ = out[:, N/2:]
    # result = a * sigmoid(a) ... no: GLU(x) = x1 * sigmoid(x2)
    # where x1 = first half, x2 = second half
    # result has N/2 columns
    # We need to handle this: each block of BN covers either first or second half
    half_n = N // 2
    # Determine if this block is in first half or second half
    # result column index = offs_n if offs_n < half_n else offs_n - half_n
    # For first half: result = a * sigmoid(b) where a = acc, b = acc at (offs_n + half_n)
    # For second half: not needed, result only has half_n columns

    # We only store the first half result. For blocks in the first half:
    # load the second half values
    offs_n2 = offs_n + half_n
    w_ptrs2 = w_ptr + (offs_n2[None, :] * K) + offs_k[:, None]
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        w_tile2 = tl.load(w_ptrs2)
        acc2 += tl.dot(t, w_tile2)
        w_ptrs2 += BK
    b_val2 = tl.load(b_ptr + offs_n2)
    acc2 += b_val2[None, :]

    # result = acc * sigmoid(acc2)
    result = acc * tl.sigmoid(acc2)

    # store to out: [M, half_n]
    out_ptrs = out_ptr + (offs_m[:, None] * half_n) + offs_n[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size * 2
        half_n = self.hidden_size

        out = torch.empty((M, half_n), device=x.device, dtype=x.dtype)

        w = self.linear.weight  # [N, K]
        b = self.linear.bias    # [N]

        BM = 32
        BN = 32
        BK = 32
        num_n = half_n // BN
        grid = (M // BM * num_n,)

        _mm_glu_kernel[grid](
            x, y, w, b, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
