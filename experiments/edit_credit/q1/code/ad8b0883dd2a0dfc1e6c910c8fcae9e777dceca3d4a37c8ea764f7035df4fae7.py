import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_f32(
    xp, yp, op,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mmask = rm[:, None] < M
    nmask = rn[None, :] < N
    kmask = rk[:, None] < K

    ap = xp + rm[:, None] * K + rk[None, :]
    # candidate-B single-variable: b advance +=N
    bp = yp + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(ap, mask=mmask & kmask, other=0.0)
        b = tl.load(bp, mask=nmask & kmask, other=0.0)
        acc += tl.dot(a, b)
        ap += BK
        bp += N
    s = acc
    q = tl.floor(s * 0.5)
    r = s - 2.0 * q
    r = tl.where(r >= 2.0, r - 2.0, r)
    op_ = op + rm[:, None] * N + rn[None, :]
    tl.store(op_, r, mask=(rm[:, None] < M) & (rn[None, :] < N))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        M, K = x.shape
        N = y.shape[1]
        o = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_fmod_f32[grid](x, y, o, M, N, K, BM=BM, BN=BN, BK=BK)
        return o
