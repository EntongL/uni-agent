import torch
import triton
import triton.language as tl


@triton.jit
def _linear_abs_polar_kernel(
    X, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N
    k_mask = offs_k < K

    # X: (M, K) -> (BM, BK); W: (N, K) -> (BN, BK)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        # (BM,1,BK) * (1,BN,BK) -> (BM,BN,BK); reduce over K (axis 2)
        acc += tl.sum(a[:, None, :] * b[None, :, :], axis=2)
        x_ptrs += BK
        w_ptrs += BK

    bval = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bval[None, :]

    # abs
    r = tl.abs(acc)
    # polar(r, r) = r * (cos(r) + i sin(r))
    c = tl.cos(r)
    s = tl.sin(r)
    re = r * c
    im = r * s

    out_ptrs = OUT + (offs_m[:, None] * N + offs_n[None, :]) * 2
    omask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptrs, re, mask=omask)
    tl.store(out_ptrs + 1, im, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        W = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)
        M, K = x.shape
        N = W.shape[0]

        out = torch.empty((M, N, 2), device=x.device, dtype=torch.float32)

        # Fixed power-of-2 tiles that exactly cover the reference shapes
        # (M=16, N=16, K=8); masked loads keep K=8 exact (no tl.dot K>=16 pad).
        BM = 16
        BN = 16
        BK = 8

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_abs_polar_kernel[grid](
            x, W, b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )

        # interleave (M, N, 2) -> (M, N) complex64
        return out.view(M, N, 2).reshape(M, N, -1).view(torch.complex64)
