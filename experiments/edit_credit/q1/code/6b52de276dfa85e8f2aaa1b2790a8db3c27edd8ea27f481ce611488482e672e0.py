import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, M, C, N, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_C)
    offs_n = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)

    x_ptrs = x_ptr + offs_m[:, None, None] * C * N + offs_c[None, :, None] * N + offs_n[None, None, :]

    mask_m = offs_m[:, None, None] < M
    mask_c = offs_c[None, :, None] < C
    mask_n = offs_n[None, None, :] < N
    mask = mask_m & mask_c & mask_n

    x = tl.load(x_ptrs, mask=mask, other=float("-inf"))

    m = tl.max(x, axis=1)  # [BLOCK_M, BLOCK_M]
    m = tl.maximum(m, 1e-30)

    log2m = tl.math.log2(m)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, log2m, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, C, N = x.shape
        out = torch.empty((M, 1, N), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_M = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_M))
        _max_log2_kernel[grid](x, out, M, C, N, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C)
        return out
