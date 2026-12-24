import torch
import triton
import triton.language as tl


@triton.jit
def _triton_gemm_fmod_kernel(A, B, C,
                             M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    ap = A + rm[:, None] * K + rk[None, :]
    bp = B + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for ks in tl.range(0, K, BK):
        av = tl.load(ap)
        bv = tl.load(bp)
        acc += tl.dot(av, bv)
        ap += BK
        bp += BK * N
    q = tl.floor(acc * 0.5)
    o = acc - (2.0 * q)
    op = C + rm[:, None] * N + rn[None, :]
    tl.store(op, o)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._cand_gemm = None

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        d = x.dtype
        dev = x.device
        M = x.shape[0]
        K = x.shape[1]
        N = y.shape[1]
        x0 = torch.as_strided(x, (M, K), (K, 1))
        y0 = torch.as_strided(y, (K, N), (N, 1))
        mmref = torch.mm(x0, y0)
        out = torch.empty((M, N), device=dev, dtype=d)
        _triton_gemm_fmod_kernel[(M // 64, N // 128)](
            x0, y0, out,
            M=M, N=N, K=K, BM=64, BN=128, BK=32, num_warps=8,
        )
        return out
