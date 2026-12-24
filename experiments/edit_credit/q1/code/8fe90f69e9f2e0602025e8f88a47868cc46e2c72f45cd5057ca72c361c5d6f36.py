import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr, out_ptr,
    M, N, K,
    R,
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

    # offs_n indexes the expanded output dim (0..N*R-1); source row is offs_n // R
    src_n = offs_n // R

    mask_m = offs_m < M
    mask_n = offs_n < N * R
    mask_k = offs_k < K
    mask = mask_m[:, None, None] & mask_n[None, :, None] & mask_k[None, None, :]

    # x is (M, N, K); out is (M, N*R, K)
    x_ptrs = x_ptr + offs_m[:, None, None] * (N * K) \
        + src_n[None, :, None] * K \
        + offs_k[None, None, :]
    out_ptrs = out_ptr + offs_m[:, None, None] * (N * R * K) \
        + offs_n[None, :, None] * K \
        + offs_k[None, None, :]

    x = tl.load(x_ptrs, mask=mask, other=0.0)
    y = x * multiplier
    tl.store(out_ptrs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super().__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        R = self.repeat_times
        out = torch.empty((M, N * R, K), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N * R, BLOCK_N), triton.cdiv(K, BLOCK_K))
        _mul_repeat_interleave_kernel[grid](
            x, out, M, N, K, R, self.multiplier,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
