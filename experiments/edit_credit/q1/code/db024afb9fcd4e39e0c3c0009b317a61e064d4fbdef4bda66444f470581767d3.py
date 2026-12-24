import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr,
                 N, M, K,
                 s0, s1,
                 BM: tl.constexpr, BK: tl.constexpr,
                 num_warps: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)

    # source dims for this output position:
    # out[m,k] = x[(m - s0) % N, (k - s1) % M, n]
    # sm shape (BM,), sk shape (BK,) -> broadcast to (BM, BK)
    sm = ((offs_m - s0) % N)[:, None]
    sk = ((offs_k - s1) % M)[None, :]

    base = sm * (M * K) + sk * K
    mmask = offs_m[:, None] < M
    kmask = offs_k[None, :] < K
    mask = mmask & kmask

    for n in range(0, K):
        ptrs = x_ptr + base + n
        val = tl.load(ptrs, mask=mask)
        optrs = out_ptr + offs_m[:, None] * (M * K) + offs_k[None, :] * K + n
        tl.store(optrs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        N, M, K = x.shape
        s0, s1 = self.shift
        out = torch.empty_like(x)

        BM = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(K, BK))
        _roll_kernel[grid](
            x, out,
            N, M, K,
            s0, s1,
            BM, BK,
            num_warps=4,
        )
        return out
