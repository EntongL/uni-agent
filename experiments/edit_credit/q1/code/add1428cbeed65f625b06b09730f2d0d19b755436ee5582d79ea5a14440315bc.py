import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_matmul_kernel(XP, WP, BP, OP,
                       M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    i_m = tl.program_id(0)
    i_n = tl.program_id(1)

    offs_m = i_m * BM + tl.arange(0, BM)
    offs_n = i_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = XP + offs_m[:, None] * K + offs_k[None, :]
    # W shape (2N, K) row-major. W[n,k] addr = WP + n*K + k
    # We load (BK, BN) tiles: element[ki,ni] = W[offs_n[ni], offs_k[ki]]
    w1_base = WP + offs_n[None, :] * K + offs_k[:, None]
    w2_base = WP + (offs_n + N)[None, :] * K + offs_k[:, None]

    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    acc_v = tl.zeros((BM, BN), dtype=tl.float32)

    mmask = offs_m < M
    nmask = offs_n < N

    for _k in range(tl.cdiv(K, BK)):
        k_lo = _k * BK
        km = (k_lo + offs_k) < K
        a_mk = mmask[:, None] & km[None, :]
        b_kn = km[:, None] & nmask[None, :]

        a_frag = tl.load(x_base + k_lo, mask=a_mk, other=0.)
        w1_frag = tl.load(w1_base + k_lo, mask=b_kn, other=0.)
        w2_frag = tl.load(w2_base + k_lo, mask=b_kn, other=0.)

        acc_u = tl.dot(a_frag, w1_frag, acc_u)
        acc_v = tl.dot(a_frag, w2_frag, acc_v)

    bu = tl.load(BP + offs_n, mask=nmask, other=0.).to(tl.float32)
    bv = tl.load(BP + N + offs_n, mask=nmask, other=0.).to(tl.float32)
    acc_u += bu[None, :]
    acc_v += bv[None, :]

    glu_res = acc_u * tl.sigmoid(acc_v)

    o_ptrs = OP + offs_m[:, None] * N + offs_n[None, :]
    o_mk = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(o_ptrs, glu_res.to(OP.dtype.element_ty), mask=o_mk)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.linear = nn.Linear(input_features, 2 * output_features)
        self._of = output_features

    def forward(self, x):
        M, K = x.size()
        N = self._of
        wt = self.linear.weight
        bs = self.linear.bias
        out_t = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM_val = 16
        BN_val = 16
        BK_val = 16

        gm = triton.cdiv(M, BM_val)
        gn = triton.cdiv(N, BN_val)
        _glu_matmul_kernel[(gm, gn)](x, wt, bs, out_t, M, N, K,
                                     BM=BM_val, BN=BN_val, BK=BK_val)
        return out_t
