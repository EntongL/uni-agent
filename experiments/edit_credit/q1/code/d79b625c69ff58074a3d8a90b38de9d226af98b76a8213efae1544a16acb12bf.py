import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

@triton.jit
def _linear_kernel(Xp, Wp, Bp, Yp,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # X : [M, K]  (row-major)
    # W : [N, K]  (nn.Linear weight, row-major)  ->  y = X @ W^T + b
    # Y : [M, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_mask = offs_k < K
        x_ptrs = Xp + offs_m[:, None] * K + (k + offs_k)[None, :]
        w_ptrs = Wp + offs_n[None, :] * K + (k + offs_k)[:, None]
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    b = tl.load(Bp + offs_n, mask=n_mask, other=0.0)
    acc = acc + b[None, :]

    y_ptrs = Yp + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Yp.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _clamp_relu_kernel(Xp, Yp,
                       numel,
                       cmin, cmax,
                       BLOCK: tl.constexpr,
                       APPLY_RELU: tl.constexpr, APPLY_CLAMP: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(Xp + offs, mask=mask, other=0.0)
    if APPLY_RELU:
        x = tl.maximum(x, 0.0)
    if APPLY_CLAMP:
        x = tl.minimum(tl.maximum(x, cmin), cmax)
    tl.store(Yp + offs, x, mask=mask)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _next_pow2(n):
    p = 16
    while p < n:
        p *= 2
    return p


def _run_linear(x, w, b):
    # x: [M, K], w: [N, K], b: [N]  ->  [M, N]
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)

    BM = _next_pow2(min(M, 64))
    BN = _next_pow2(min(N, 64))
    BK = _next_pow2(min(K, 64))
    if BM < 16:
        BM = 16
    if BN < 16:
        BN = 16
    if BK < 16:
        BK = 16

    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_kernel[grid](x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
    return out


def _run_clamp_relu(x, cmin, cmax, apply_relu, apply_clamp):
    numel = x.numel()
    out = torch.empty_like(x)
    BLOCK = 1024
    grid = (triton.cdiv(numel, BLOCK),)
    _clamp_relu_kernel[grid](x, out, numel, cmin, cmax,
                             BLOCK=BLOCK,
                             APPLY_RELU=apply_relu,
                             APPLY_CLAMP=apply_clamp)
    return out


# ---------------------------------------------------------------------------
# Candidate model
# ---------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        # Pipeline: linear1 -> relu -> linear2 -> clamp(min, max)
        x = x.contiguous()
        l1 = self.module_dict["linear1"]
        r = self.module_dict["relu"]
        l2 = self.module_dict["linear2"]

        x = _run_linear(x, l1.weight, l1.bias)
        x = _run_clamp_relu(x, 0.0, 0.0, apply_relu=True, apply_clamp=False)
        x = _run_linear(x, l2.weight, l2.bias)
        x = _run_clamp_relu(x, self.clamp_min, self.clamp_max,
                            apply_relu=False, apply_clamp=True)
        return x
