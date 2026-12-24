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
    pid_t = tl.program_id(2)

    ar_n = tl.arange(0, BN)
    ar_k = tl.arange(0, BK)
    ar_l = tl.arange(0, BL)

    offs_n = ar_n[None, None, :]
    offs_k = ar_k[:, None, None]
    offs_l = ar_l[None, :, None]

    n = pid_t // (BK * BL) + offs_n
    k = (pid_t // BL) % BK + offs_k
    l = pid_t % BL + offs_l

    mask = (n < N) & (k < K) & (l < L)

    src_off = (pid_m * N + n) * K * L + k * L + l
    block = tl.load(src_ptr + src_off, mask=mask)

    dst_off = ((pid_m * REP + pid_r) * N + n) * K * L + k * L + l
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

        BN, BK, BL = 4, 16, 16
        grid = (M, REP, N * triton.cdiv(K, BK) * triton.cdiv(L, BL))
        _clone_repeat_interleave_kernel[grid](
            x, out, M, N, K, L, REP,
            BN=BN, BK=BK, BL=BL,
        )
        return out
