import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(Xp, Yp, Op,
                       B, M, K, N,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (M * N)
    r = pid % (M * N)
    m0 = (r // N) * BM
    n0 = (r % N) * BN

    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    xb = Xp + b * M * K
    yb = Yp + b * K * N
    ob = Op + b * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(xb + offs_m[:, None] * K + offs_k[None, :])
        c = tl.load(yb + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, c, acc)

    out = (acc * acc).to(Op.dtype.element_ty)
    tl.store(ob + offs_m[:, None] * N + offs_n[None, :], out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        o = torch.empty((B, M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        BK = 16
        grid = (B * triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _bmm_square_kernel[grid](x, y, o, B, M, K, N, BM=BM, BN=BN, BK=BK)
        return o
