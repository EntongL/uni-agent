import torch
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    src_ptr, dst_ptr,
    M, N, K,
    REP: tl.constexpr,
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

    # read a source block of shape (M, N, K)
    src_off = offs_m[:, None, None] * (N * K) + offs_n[None, :, None] * K + offs_k[None, None, :]
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    mask = mask_m[:, None, None] & mask_n[None, :, None] & mask_k[None, None, :]

    block = tl.load(src_ptr + src_off, mask=mask)

    # write REP copies along dim 0 at dst[(2i+r), j, k] = src[i, j, k]
    base_off = offs_m[:, None, None] * (REP * N * K) + offs_n[None, :, None] * K + offs_k[None, None, :]
    for r in tl.static_range(REP):
        dst_off = base_off + r * (N * K)
        tl.store(dst_ptr + dst_off, block, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape[0], x.shape[1], x.shape[2]
        REP = int(self.repeat_times)
        out = torch.empty((M * REP, N, K), dtype=x.dtype, device=x.device)

        BLOCK_M = 8
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), triton.cdiv(K, BLOCK_K))
        _clone_repeat_interleave_kernel[grid](
            x, out, M, N, K, REP,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
