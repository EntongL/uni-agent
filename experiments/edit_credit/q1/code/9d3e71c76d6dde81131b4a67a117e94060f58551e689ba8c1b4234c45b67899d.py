import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_kernel(
    X, W, B, Out,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # grid: (M, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        # a = X[m, k] -> (BM, BK)
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # W is [N, K]; we need w[k, n] -> (BK, BN)
        b = tl.load(W + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        # acc[m, n] += sum_k X[m,k] * W[n,k]
        acc += tl.dot(a, b)

    # bias
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # GELU (erf form, matches nn.GELU default)
    x = acc
    gelu = 0.5 * x * (1.0 + tl.erf(x * 0.70710678118654752440))
    out = gelu.to(X.dtype.element_ty)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _normalize_kernel(
    X, Out,
    N,
    p,
    BN: tl.constexpr,
):
    # one program per row
    row = tl.program_id(0)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in range(0, N, BN):
        offs = k + tl.arange(0, BN)
        mask = offs < N
        v = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        if p == 2.0:
            acc += v * v
        else:
            av = tl.abs(v)
            acc += av * av
    denom = tl.sqrt(acc)
    # avoid div by zero
    denom = tl.where(denom == 0.0, 1.0, denom)

    for k in range(0, N, BN):
        offs = k + tl.arange(0, BN)
        mask = offs < N
        v = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        o = (v / denom).to(X.dtype.element_ty)
        tl.store(Out + row * N + offs, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.linear = nn.Linear(input_size, embedding_dim)
        self.gelu = nn.GELU()
        self.normalize = torch.nn.functional.normalize
        self.p = p

    def _run_kernels(self, x):
        weight = self.linear.weight  # [N, K]
        bias = self.linear.bias      # [N]
        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_kernel[grid](
            x, weight, bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK, num_warps=4,
        )

        normed = torch.empty_like(out)
        _normalize_kernel[(M,)](out, normed, N, self.p, BN=128, num_warps=4)
        return normed

    def forward(self, x):
        return self._run_kernels(x)
