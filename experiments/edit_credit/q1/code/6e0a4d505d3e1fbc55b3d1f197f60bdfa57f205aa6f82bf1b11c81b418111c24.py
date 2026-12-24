import torch
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    src_ptr, dst_ptr,
    M, N, K, L,
    REP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, BL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_n = tl.program_id(2)
    pid_k = tl.program_id(3)
    pid_l = tl.program_id(4)

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_l = pid_l * BL + tl.arange(0, BL)

    # source element (m, j, k, l) -> linear index
    src_off = (pid_m * N + offs_n) * K * L + offs_k * L + offs_l
    mask = (offs_n < N) & (offs_k < K) & (offs_l < L)
    block = tl.load(src_ptr + src_off, mask=mask)

    # dst[(m*REP+r), j, k, l] = src[m, j, k, l]
    dst_off = ((pid_m * REP + pid_r) * N + offs_n) * K * L + offs_k * L + offs_l
    tl.store(dst_ptr + dst_off, block, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        M, N, K, L = x.shape
        REP = int(self.repeat_times)

        out = torch.empty((M * REP, N, K, L), dtype=x.dtype, device=x.device)

        grid = (M, REP, triton.cdiv(N, 4), triton.cdiv(K, 16), triton.cdiv(L, 16))
        _clone_repeat_interleave_kernel[grid](
            x, out, M, N, K, L, REP,
            BN=4, BK=16, BL=16,
        )
        return out
