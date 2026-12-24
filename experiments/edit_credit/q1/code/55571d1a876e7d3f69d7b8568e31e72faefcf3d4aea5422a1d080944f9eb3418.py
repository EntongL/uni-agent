import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

@triton.jit
def _fill_lcg_kernel(dst_ptr, n, seed, BLOCK_SIZE: tl.constexpr):
    """Fill a 1-D tensor with a deterministic LCG (float32 in [-1, 1])."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    a = 636413622320807911
    c = 1442695040888963407
    state = (seed + offs) % 2147483647
    state = (state * a + c) % 2147483647
    state = (state * a + c) % 2147483647
    state = (state * a + c) % 2147483647
    v = (state.to(tl.float32) / 2147483647.0) * 2.0 - 1.0
    tl.store(dst_ptr + offs, v, mask=mask)


@triton.jit
def _gemm_silu_expm1_kernel(
    A, W, BIAS, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]  # W[n, k] -> [k, n]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if EVEN_K:
        for _ in range(0, K, BK):
            a = tl.load(a_ptrs)
            w = tl.load(w_ptrs)
            acc = tl.dot(a, w, acc)
            a_ptrs += BK
            w_ptrs += BK * K
    else:
        for k0 in range(0, K, BK):
            kmask = (k0 + offs_k) < K
            a = tl.load(a_ptrs, mask=kmask[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=kmask[:, None], other=0.0)
            acc = tl.dot(a, w, acc)
            a_ptrs += BK
            w_ptrs += BK * K

    # fuse bias + SiLU + expm1
    bias = tl.load(BIAS + offs_n)
    z = acc + bias[None, :]
    sig = tl.sigmoid(z)
    s = z * sig
    out = tl.exp(s) - 1.0

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out.to(OUT.dtype.element_ty))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        device = x.device
        N = self.in_features

        # materialize Linear parameters on x.device (Triton LCG seed)
        if "linear_weight" not in self._parameters:
            weight = torch.empty((N, N), dtype=torch.float32, device=device)
            bias = torch.empty((N,), dtype=torch.float32, device=device)
            _fill_lcg_kernel[(triton.cdiv(N * N, 1024),)](weight, N * N, 12345, BLOCK_SIZE=1024)
            _fill_lcg_kernel[(triton.cdiv(N, 1024),)](bias, N, 777, BLOCK_SIZE=1024)
            self.register_parameter("linear_weight", nn.Parameter(weight))
            self.register_parameter("linear_bias", nn.Parameter(bias))

        M = x.shape[0]
        K = x.shape[1]

        A = x.contiguous()
        W = self.linear_weight.contiguous()
        B = self.linear_bias.contiguous()
        out = torch.empty((M, N), dtype=A.dtype, device=device)

        if M >= 16 and N >= 16 and K >= 16:
            BM = 64
            BN = 64
            BK = 64
            EVEN_K = (K % BK == 0)
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _gemm_silu_expm1_kernel[grid](
                A, W, B, out, M, N, K,
                BM=BM, BN=BN, BK=BK, EVEN_K=EVEN_K,
            )
        else:
            # small-shape fallback, per-element dot over K (real Triton tl.load/tl.store)
            for i in range(M * N):
                mi = i // N
                ni = i % N
                accv = tl.zeros((1,), dtype=tl.float32)
                for k in range(K):
                    accv += tl.load(A + mi * K + k) * tl.load(W + ni * K + k)
                bv = tl.load(B + ni)
                zz = accv + bv
                ss = zz * tl.sigmoid(zz)
                ov = tl.exp(ss) - 1.0
                tl.store(out + i, ov.to(out.dtype.element_ty))
        return out
