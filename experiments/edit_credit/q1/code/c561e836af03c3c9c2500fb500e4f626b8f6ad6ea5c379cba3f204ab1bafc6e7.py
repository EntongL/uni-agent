import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    X, OUT,
    M, N, K,          # input dims: M, N, K
    R,                # repeat_times
    multiplier,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # output dim1 index -> input dim1 index = n // R
    src_n = offs_n // R

    mask_m = offs_m < M
    mask_n = offs_n < N * R
    mask_k = offs_k < K
    mask = mask_m[:, None, None] & mask_n[None, :, None] & mask_k[None, None, :]

    # X is (M, N, K); OUT is (M, N*R, K)
    x_ptrs = X + (offs_m[:, None, None] * N + src_n[None, :, None]) * K + offs_k[None, None, :]
    x = tl.load(x_ptrs, mask=mask)
    x = x * multiplier

    out_ptrs = OUT + (offs_m[:, None, None] * (N * R) + offs_n[None, :, None]) * K + offs_k[None, None, :]
    tl.store(out_ptrs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super().__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        M, N, K = x.shape
        R = self.repeat_times
        out_shape = list(x.shape)
        out_shape[self.input_size] = N * R
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        # tile sizes
        BLOCK_M = 1
        BLOCK_N = 16
        BLOCK_K = 128
        if K < BLOCK_K:
            BLOCK_K = max(1, triton.next_power_of_2(K))
        if (N * R) < BLOCK_N:
            BLOCK_N = max(1, triton.next_power_of_2(N * R))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N * R, BLOCK_N), triton.cdiv(K, BLOCK_K))
        _mul_repeat_interleave_kernel[grid](
            x, out,
            M, N, K,
            R,
            self.multiplier,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
