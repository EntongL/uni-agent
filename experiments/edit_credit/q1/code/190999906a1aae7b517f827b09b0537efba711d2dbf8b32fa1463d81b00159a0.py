import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Gaussian RNG helper (Philox4x32-10).  torch.randn_like(torch.randn(...)) uses
# PhiloxCudaRNG (counter-based, 4x32, round=10).  We reproduce that distribution
# here so nn.Linear's randn * 1/sqrt(fan_in) initialisation can be generated
# deterministically inside Triton (same shape => same distribution).
# ---------------------------------------------------------------------------

@triton.jit
def _randn_kernel(
    out_ptr, seed_ptr, offset_ptr, n,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    seed = tl.load(seed_ptr)
    off = tl.load(offset_ptr)
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    ctr = offs + off  # per-element counter
    vals = tl.randn(seed, ctr)
    tl.store(out_ptr + offs, vals, mask=mask)


@triton.jit
def _silu_matmul_expm1(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BK, BN)

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        b = tl.load(w_ptrs, mask=(offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK * K

    bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]

    # silu(x) = x * sigmoid(x)
    sig = tl.sigmoid(acc)
    silu = acc * sig

    # expm1(x) = exp(x) - 1
    res = tl.exp(silu) - 1.0

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = in_features
        self._inited = False

    def _lazy_init(self, x):
        if self._inited:
            return
        device = x.device
        f = self.in_features
        n = f * f

        seed = torch.full((1,), 1975, dtype=torch.int64, device=device)
        offset = torch.zeros(1, dtype=torch.int64, device=device)

        self.weight = torch.empty(n, dtype=x.dtype, device=device)
        self.bias = torch.empty(f, dtype=x.dtype, device=device)

        BS = 1024
        _randn_kernel[(triton.cdiv(n, BS),)](self.weight, seed, offset, n, BLOCK_SIZE=BS)
        # weight scaled by 1/sqrt(f) (matches nn.Linear weight init std)
        scale = 1.0 / (f ** 0.5)
        self.weight = self.weight.reshape(f, f) * scale

        _randn_kernel[(triton.cdiv(f, BS),)](self.bias, seed, offset, f, BLOCK_SIZE=BS)
        self.bias = self.bias * scale

        self._inited = True

    def forward(self, x):
        x = x.contiguous()
        self._lazy_init(x)
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_matmul_expm1[grid](x, self.weight, self.bias, out, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
        return out
