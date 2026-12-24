import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mm_glu_kernel(
    x_ptr, y_ptr, w_ptr, b_ptr, out_ptr,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: [M, K], y: [K, K], w: [N, K], b: [N]
    # t = x @ y : [M, K]
    # full = t @ w.T + b : [M, N]
    # out = full[:, :N/2] * sigmoid(full[:, N/2:]) : [M, N/2]
    #
    # Fused: out[m, n] = (sum_k x[m,k]*y[k,k2]) @ w[n,:] + b[n]
    #        = sum_k2 (sum_k x[m,k]*y[k,k2]) * w[n,k2] + b[n]
    #
    # We loop over k2 (the intermediate dim = K), and for each k2 tile,
    # compute the partial t tile = x @ y[:, k2_tile], then dot with w[n, k2_tile]
    half_n = N // 2
    pid = tl.program_id(0)
    num_n = half_n // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    # acc_a for first half, acc_b for second half
    acc_a = tl.zeros((BM, BN), dtype=tl.float32)
    acc_b = tl.zeros((BM, BN), dtype=tl.float32)

    # Loop over the intermediate dimension k2 in steps of BK
    for k2 in range(0, K, BK):
        offs_k2 = k2 + tl.arange(0, BK)
        # Load x tile: [BM, BK] -- but we need x @ y[:, k2:k2+BK]
        # y[:, k2:k2+BK] is [K, BK]
        # t_tile = x @ y[:, k2:k2+BK] : [BM, BK]
        offs_k = tl.arange(0, BK)
        x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
        y_ptrs = y_ptr + (offs_k[:, None] * K) + offs_k2[None, :]

        t_tile = tl.zeros((BM, BK), dtype=tl.float32)
        for k in range(0, K, BK):
            x_tile = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
            y_tile = tl.load(y_ptrs)
            t_tile += tl.dot(x_tile, y_tile)
            x_ptrs += BK
            y_ptrs += BK * K

        # Now t_tile is [BM, BK] representing t[:, k2:k2+BK]
        # acc_a += t_tile @ w[offs_n, k2:k2+BK].T
        # w[offs_n, k2:k2+BK] is [BN, BK], we need [BK, BN]
        w_a_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k2[:, None]
        w_a_tile = tl.load(w_a_ptrs)  # [BK, BN]
        acc_a += tl.dot(t_tile, w_a_tile)

        # acc_b += t_tile @ w[offs_n + half_n, k2:k2+BK].T
        w_b_ptrs = w_ptr + ((offs_n + half_n)[None, :] * K) + offs_k2[:, None]
        w_b_tile = tl.load(w_b_ptrs)  # [BK, BN]
        acc_b += tl.dot(t_tile, w_b_tile)

    # Add biases
    b_a = tl.load(b_ptr + offs_n)
    b_b = tl.load(b_ptr + offs_n + half_n)
    acc_a += b_a[None, :]
    acc_b += b_b[None, :]

    # GLU
    result = acc_a * tl.sigmoid(acc_b)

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
        w = self.linear.weight
        b = self.linear.bias

        BM, BN, BK = 32, 32, 32
        grid = ((M // BM) * (half_n // BN),)
        _fused_mm_glu_kernel[grid](
            x, y, w, b, out, M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
