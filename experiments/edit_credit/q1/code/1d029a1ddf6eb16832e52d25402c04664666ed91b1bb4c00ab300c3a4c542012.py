import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_nan2num_kernel(A, B, C,
                        M, N, K,
                        sam, sak,
                        sbn, sbk,
                        scm, scn,
                        FLT_MAX, NEG_FLT_MAX,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    A_base = A + b * sam
    B_base = B + b * sbn
    C_base = C + b * scm

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_base + offs_m[:, None] * sak + offs_k[None, :]
    b_ptrs = B_base + offs_k[:, None] * sbk + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=C.dtype.element_ty)
    for _ in tl.range(0, K, BK):
        a = tl.load(a_ptrs)
        bmat = tl.load(b_ptrs)
        acc += tl.dot(a, bmat)
        a_ptrs += BK
        b_ptrs += BK * sbk

    # nan_to_num: replace NaN with 0, +inf with FLT_MAX, -inf with NEG_FLT_MAX
    isnan_mask = (acc != acc)
    acc = tl.where(isnan_mask, 0.0, acc)
    # After NaN removal, detect inf: inf * 0.0 produces NaN (!= 0), finite * 0.0 == 0
    prod0 = acc * 0.0
    isposinf = (prod0 != 0.0) & (acc > 0)
    isneginf = (prod0 != 0.0) & (acc < 0)
    acc = tl.where(isposinf, FLT_MAX, acc)
    acc = tl.where(isneginf, NEG_FLT_MAX, acc)

    c_ptrs = C_base + offs_m[:, None] * scm + offs_n[None, :] * scn
    tl.store(c_ptrs, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x, y):
        batch, M, K = x.shape
        _, K2, N = y.shape
        c = torch.empty((batch, M, N), device=x.device, dtype=x.dtype)

        BM = 128
        BN = 128
        BK = 64

        sam = M * K
        sak = 1
        sbn_batch = K * N
        sbk = N
        scm = N
        scn = 1

        finfo = torch.finfo(x.dtype)
        FLT_MAX = finfo.max
        NEG_FLT_MAX = -finfo.max

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), batch)
        _bmm_nan2num_kernel[grid](
            x, y, c,
            M, N, K,
            sam, sak,
            sbn_batch, sbk,
            scm, scn,
            FLT_MAX, NEG_FLT_MAX,
            BM=BM, BN=BN, BK=BK,
        )
        return c
