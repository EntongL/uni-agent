import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    A_ptr, B_ptr, C_ptr, bias_ptr, out_ptr,
    M, N, K,
    sa_mb, sa_mk,
    sb_kb, sb_kn,
    sc_mb, sc_mn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    A_off = b * sa_mb + rm[:, None] * sa_mk + rk[None, :]
    B_off = b * sb_kb + rk[:, None] * sb_kn + rn[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A_ptr.dtype.element_ty)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(A_ptr + A_off)
        bb = tl.load(B_ptr + B_off)
        acc += tl.dot(a, bb)
        A_off += BLOCK_K * sa_mk
        B_off += BLOCK_K * sb_kn

    cm = b * sc_mb + rm[:, None] * sc_mn + rn[None, :]
    bias_off = b * M * N + rm[:, None] * N + rn[None, :]

    bias = tl.load(bias_ptr + bias_off)
    c = tl.load(C_ptr + cm)

    x = acc + bias
    res = (x != c)
    tl.store(out_ptr + bias_off, res)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


def _batch_stride(t, last):
    # total stride of the batch axis = sum of all lower-dim strides
    st = t.stride()
    if t.dim() == last + 1:
        return st[0]
    return sum(st[1:])


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        M, N, K = self.M, self.N, self.K
        A = A.contiguous()
        B = B.contiguous()
        C = C.contiguous()
        bias = self.bias.contiguous()

        sa_mb = _batch_stride(A, 2)
        sa_mk = A.stride(1)
        sb_kb = _batch_stride(B, 2)
        sb_kn = B.stride(1)
        sc_mb = _batch_stride(C, 2)
        sc_mn = C.stride(1)

        if A.dim() == 4:
            Bb = A.shape[0]
            out = torch.empty((Bb, M, N), device=A.device, dtype=torch.bool)
        else:
            Bb = 1
            out = torch.empty((M, N), device=A.device, dtype=torch.bool)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)
        grid = (M // BM, N // BN, Bb)
        _baddbmm_ne_kernel[grid](
            A, B, C, bias, out, M, N, K,
            sa_mb, sa_mk, sb_kb, sb_kn, sc_mb, sc_mn,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out
