import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

@triton.jit
def _silu_expm1_kernel(PRE, OUT, total, BLOCK_SIZE: tl.constexpr):
    """Fused elementwise:  out = expm1(silu(pre))."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    z = tl.load(PRE + offs, mask=mask)
    sig = tl.sigmoid(z)
    s = z * sig
    r = tl.exp(s) - 1.0
    tl.store(OUT + offs, r, mask=mask)


@triton.jit
def _gemm_silu_expm1_kernel(
    A, W, BIAS, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Fused Linear (x @ W^T + b) + SiLU + expm1."""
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
        M, K = x.shape
        N = self.in_features

        if not hasattr(self, "_linear"):
            self._linear = nn.Linear(N, N, bias=True).to(device=device)

        A = x.contiguous()
        W = self._linear.weight.contiguous()
        B = self._linear.bias.contiguous()
        out = torch.empty((M, N), dtype=A.dtype, device=device)

        BM = 64
        BN = 64
        BK = 64
        EVEN_K = (K % BK == 0)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_silu_expm1_kernel[grid](
            A, W, B, out, M, N, K,
            BM=BM, BN=BN, BK=BK, EVEN_K=EVEN_K,
        )
        return out
