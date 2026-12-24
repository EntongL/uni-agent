import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, S,
                    B, M, K, N,
                    BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr):
    # Exactly one program per (m, n, b) output slot => deterministic non-atomic
    # stores, no cross-program accumulator races. Each program owns its own
    # scalar and writes it exactly once.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # x[b]: (M, K) row-major -> (M, Kp) padded view;  y[b]: (K, N) -> (Kp, N).
    x_base = X + b * M * K
    y_base = Y + b * K * N

    x_row = x_base + offs_m[:, None] * K
    x_col = offs_k[None, :]
    a_ptrs = x_row + x_col
    a = tl.load(a_ptrs,
                mask=(offs_m[:, None] < M) & (x_col < K),
                other=0.0)

    y_col = y_base + offs_k[:, None] * N + offs_n[None, :]
    bb = tl.load(y_col,
                 mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                 other=0.0)

    # tl.dot requires >=16x16; reshape 3D views to 2D blocks and pad K to 2^k.
    a2 = tl.reshape(a, (BLOCK_M * BLOCK_K,))
    bb2 = tl.reshape(bb, (BLOCK_K * BLOCK_N,))
    c2 = tl.dot(a2, bb2)  # (BLOCK_M*BLOCK_K, BLOCK_K*BLOCK_N)

    c = tl.reshape(c2, (BLOCK_M, BLOCK_K, BLOCK_K, BLOCK_N))
    cm = tl.where(
        (offs_m[:, None, None, None] < M) & (offs_n[None, None, None, :] < N),
        c, 0.0)
    cm = tl.sum(cm, 1)  # (BLOCK_M, BLOCK_K, BLOCK_N)
    cm = tl.sum(cm, 1)  # (BLOCK_M, BLOCK_N)
    val = tl.sum(cm)    # scalar == sum of the full bmm[b] tile

    s_ptr = S + b * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(s_ptr, cm, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape

        x = x.contiguous()
        y = y.contiguous()

        BLOCK_M = triton.next_power_of_2(max(M, 16))
        BLOCK_N = triton.next_power_of_2(max(N, 16))
        BLOCK_K = triton.next_power_of_2(max(K, 16))

        s = torch.empty((B * M * N,), dtype=torch.float32, device=x.device)
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N, B)
        _bmm_sum_kernel[grid](x, y, s, B, M, K, N,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return s.sum()
