import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    Ab, Bb, biasb, Cb, outb,
    batch_size, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)

    Ap = Ab + b * M * K
    Bp = Bb + b * K * N
    biasp = biasb + b * M * N
    Cp = Cb + b * M * N
    outp = outb + b * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.range(0, K, BK):
        rk = kk + tl.arange(0, BK)
        a = tl.load(Ap + rm[:, None] * K + rk[None, :])
        bb = tl.load(Bp + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, bb)

    bias = tl.load(biasp + rm[:, None] * N + rn[None, :])
    val = acc.to(bias.dtype) + bias
    c = tl.load(Cp + rm[:, None] * N + rn[None, :])
    res = (val != c)
    tl.store(outp + rm[:, None] * N + rn[None, :], res)


def _baddbmm_ne_triton(A, B, C, bias):
    batch_size, M, K = A.shape
    N = B.shape[2]
    out = torch.empty((batch_size, M, N), dtype=torch.bool, device=A.device)
    BM = 32
    BN = 64
    BK = 16
    grid = (batch_size, triton.cdiv(M, BM), triton.cdiv(N, BN))
    _baddbmm_ne_kernel[grid](
        A, B, bias, C, out,
        batch_size, M, N, K,
        BM=BM, BN=BN, BK=BK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        return _baddbmm_ne_triton(A, B, C, self.bias)
