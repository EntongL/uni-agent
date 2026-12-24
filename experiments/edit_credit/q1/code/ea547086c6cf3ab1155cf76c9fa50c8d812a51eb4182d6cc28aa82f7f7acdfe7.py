import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# GEMM: C[M, N] = A[M, K] @ B[N, K]^T   (B is the nn.Linear weight, [N, K])
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_kernel(A, B, C,
                 M, N, K,
                 sam, sak, sbn, sbk, scm, scn,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = A + rm[:, None] * sam + rk[None, :] * sak
    b_ptrs = B + rn[None, :] * sbn + rk[:, None] * sbk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * sak
        b_ptrs += BK * sbk

    c_ptrs = C + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptrs, acc)


# ---------------------------------------------------------------------------
# fused relu -> softmax(dim=1) -> hardtanh(-1, 1)
# C[m, n] = clamp( softmax( relu(A[m, :]) ), -1, 1 )
# ---------------------------------------------------------------------------
@triton.jit
def _act_softmax_kernel(A, C,
                        M, N,
                        sam, scn,
                        BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m + tl.arange(0, 1)

    base = A + rm * sam
    cbase = C + rm * scn

    max_val = tl.full((), float("-inf"), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        mask = rn < N
        x = tl.load(base + rn, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)  # relu
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    sum_exp = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        mask = rn < N
        x = tl.load(base + rn, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)  # relu
        e = tl.exp(x - max_val)
        sum_exp += tl.sum(e, axis=0)

    inv_sum = 1.0 / sum_exp
    for start in range(0, N, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        mask = rn < N
        x = tl.load(base + rn, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)  # relu
        e = tl.exp(x - max_val) * inv_sum
        e = tl.minimum(tl.maximum(e, -1.0), 1.0)  # hardtanh
        tl.store(cbase + rn, e, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.w1 = torch.randn(hidden_size, input_size) * (input_size ** -0.5)
        self.b1 = torch.zeros(hidden_size)
        self.w2 = torch.randn(num_classes, hidden_size) * (hidden_size ** -0.5)
        self.b2 = torch.zeros(num_classes)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        w1 = self.w1.to(dev)
        w2 = self.w2.to(dev)
        M, K = x.shape
        N1 = self.hidden_size
        N2 = self.num_classes

        h = torch.empty((M, N1), device=dev, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 32
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _gemm_kernel[grid1](
            x, w1, h, M, N1, K,
            x.stride(0), x.stride(1), w1.stride(0), w1.stride(1),
            h.stride(0), h.stride(1),
            BM=BM, BN=BN, BK=BK,
        )

        s = torch.empty((M, N1), device=dev, dtype=x.dtype)
        _act_softmax_kernel[(M,)](h, s, M, N1, h.stride(0), s.stride(0), BLOCK_N=128)

        out = torch.empty((M, N2), device=dev, dtype=x.dtype)
        BM2 = 16
        BN2 = 16
        BK2 = 64
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_kernel[grid2](
            s, w2, out, M, N2, N1,
            s.stride(0), s.stride(1), w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BM=BM2, BN=BN2, BK=BK2,
        )
        return out
