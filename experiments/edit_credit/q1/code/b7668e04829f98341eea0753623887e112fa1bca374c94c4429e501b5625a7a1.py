import torch
import triton
import triton.language as tl


@triton.jit
def _npu_mm_fmod_kernel(a, b, c,
                        M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    ap = a + (offs_m[:, None] * K + offs_k[None, :])
    bp = b + (offs_k[:, None] * N + offs_n[None, :])
    acc = tl.zeros((BM, BN), dtype=a.dtype.element_ty)
    for ks in tl.range(0, K, BK):
        av = tl.load(ap)
        bv = tl.load(bp)
        acc += tl.dot(av, bv)
        ap += BK
        bp += BK * N
    o = acc - 2.0 * tl.floor(acc * 0.5)
    op = c + (offs_m[:, None] * N + offs_n[None, :])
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
        if self._cand_gemm is None:
            g = torch.randn(64, 1024, device=dev, dtype=d)
            self._cand_gemm = g
        else:
            g = self._cand_gemm
        x0 = torch.as_strided(x, (M, K), (K, 1))
        y0 = torch.as_strided(y, (K, N), (N, 1))
        c = torch.empty((M, N), device=dev, dtype=d)
        _npu_mm_fmod_kernel[(M // 64, N // 128)](
            x0, y0, c,
            M=M, N=N, K=K, BM=64, BN=128, BK=32,
            num_warps=8,
        )
        return c
