import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod2_k16_f32_kahan_kernel(
    A, B, OUT,
    M, N, K,
    sam, sak, sbk, sbn, som, son,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    K_SPLIT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask_m = rm < M
    mask_n = rn < N

    acc_big = tl.zeros((BM, BN), dtype=tl.float32)
    acc_c = tl.zeros((BM, BN), dtype=tl.float32)

    for _s in range(0, K_SPLIT):
        s_off = _s * 16
        a_ptrs = A + rm[:, None] * sam + (s_off + rk)[None, :] * sak
        b_ptrs = B + (s_off + rk)[:, None] * sbk + rn[None, :] * sbn
        kc = s_off + rk
        a = tl.load(a_ptrs, mask=(mask_m[:, None] & (kc[None, :] < K)), other=0.0)
        b = tl.load(b_ptrs, mask=(mask_n[None, :] & (kc[:, None] < K)), other=0.0)
        p = tl.dot(a, b)
        t = acc_big + p
        e = (t - acc_big) - p
        f = (acc_big - (t - p)) + (p - (t - acc_big))
        e += f
        acc_big = t
        acc_c = e

    total = acc_big + acc_c
    q = tl.floor(total * 0.5)
    res = total - (q * 2.0)

    out_ptrs = OUT + rm[:, None] * som + rn[None, :] * son
    tl.store(out_ptrs, res, mask=(mask_m[:, None] & mask_n[None, :]))


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        M, K = x.shape
        K2, N = y.shape
        assert K == K2

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = min(_next_pow2(M), 64)
        BN = min(_next_pow2(N), 128)
        BK = 16
        KS = K // 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_fmod2_k16_f32_kahan_kernel[grid](
            x, y, out,
            M, N, K,
            x.stride(0), x.stride(1),
            y.stride(0), y.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=BK, K_SPLIT=KS,
        )
        return out
