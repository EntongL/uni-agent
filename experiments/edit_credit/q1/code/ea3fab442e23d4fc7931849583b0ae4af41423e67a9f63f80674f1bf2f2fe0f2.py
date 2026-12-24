import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_linear_kernel(
    X,            # [M, K] input activations
    W,            # [N, K] Linear weight
    B,            # [N]  Linear bias
    OUT,          # [M, N] output
    M, K, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # --- softmax over dim=1 (rows of K) for the rows in this block ---
    m = tl.full((BM,), float("-inf"), tl.float32)
    for k0 in tl.range(0, K, BK):
        x = tl.load(X + offs_m[:, None] * K + (k0 + offs_k)[None, :],
                    mask=mask_m[:, None] & ((k0 + offs_k)[None, :] < K),
                    other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(x, axis=1))

    denom = tl.zeros((BM,), tl.float32)
    for k0 in tl.range(0, K, BK):
        x = tl.load(X + offs_m[:, None] * K + (k0 + offs_k)[None, :],
                    mask=mask_m[:, None] & ((k0 + offs_k)[None, :] < K),
                    other=float("-inf")).to(tl.float32)
        e = tl.exp(x - m[:, None])
        e = tl.where((k0 + offs_k)[None, :] < K, e, 0.0)
        denom += tl.sum(e, axis=1)

    # --- out[m, n] = sum_k softmax(x[m,k]) * W[n,k] + B[n] ---
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in tl.range(0, K, BK):
        x = tl.load(X + offs_m[:, None] * K + (k0 + offs_k)[None, :],
                    mask=mask_m[:, None] & ((k0 + offs_k)[None, :] < K),
                    other=float("-inf")).to(tl.float32)
        e = tl.exp(x - m[:, None])
        e = tl.where((k0 + offs_k)[None, :] < K, e, 0.0)
        e = e / denom[:, None]
        e = tl.maximum(e, 0.0)          # clamp(min=0.0, max=None)
        w = tl.load(W + offs_n[None, :] * K + (k0 + offs_k)[:, None],
                    mask=mask_n[None, :] & ((k0 + offs_k)[:, None] < K),
                    other=0.0).to(tl.float32)
        acc += tl.sum(e[:, :, None] * w[None, :, :], axis=1)

    b = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += b[None, :]

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], acc.to(OUT.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)
        self.in_features = 1024
        self.out_features = num_classes

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        W = self.fc.weight
        bias = self.fc.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = 128
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _softmax_clamp_linear_kernel[grid](x, W, bias, out, M, K, N,
                                           BM=BM, BN=BN, BK=BK)
        return out
