import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, M, N, K, s0, s1,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ok = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # torch.roll(x, shifts=(s0, s1), dims=(0, 1)):
    # out[om, on, ok] = x[(om - s0) % M, (on - s1) % N, ok]
    sm = (om - s0) % M
    sn = (on - s1) % N

    xidx = sm[:, None, None] * N * K + sn[None, :, None] * K + ok[None, None, :]
    oidx = om[:, None, None] * N * K + on[None, :, None] * K + ok[None, None, :]

    mask = (om[:, None, None] < M) & (on[None, :, None] < N) & (ok[None, None, :] < K)
    vals = tl.load(x_ptr + xidx, mask=mask)
    tl.store(out_ptr + oidx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x, shift=None):
        if shift is None:
            shift = self.shift
        x = torch.nn.Identity()(x)
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty_like(x)

        s0 = shift[0] % M
        s1 = shift[1] % N

        BM, BN, BK = 16, 16, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), triton.cdiv(K, BK))
        _roll_kernel[grid](x, out, M, N, K, s0, s1,
                           BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
