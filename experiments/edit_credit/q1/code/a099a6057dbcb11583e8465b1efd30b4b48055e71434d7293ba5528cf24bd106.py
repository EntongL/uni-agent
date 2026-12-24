import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_linear_kernel(
    X, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        # x tile: (BM, BK) from X[m, k]
        x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        x_mask = mask_m[:, None] & mask_k[None, :]
        x = tl.load(x_ptrs, mask=x_mask, other=0.0).to(tl.float32)
        # tanh(x) = 2*sigmoid(x) - 1
        t = 2.0 * tl.sigmoid(x) - 1.0
        # hardswish(t) = t * clamp(t + 3, 0, 6) / 6
        g = tl.minimum(tl.maximum(t + 3.0, 0.0), 6.0)
        h = (t * g) * (1.0 / 6.0)
        # w tile: (BK, BN) from W[n, k] -> W + n*K + k
        w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
        w_mask = mask_n[None, :] & mask_k[:, None]
        w = tl.load(w_ptrs, mask=w_mask, other=0.0).to(tl.float32)
        acc = tl.dot(h, w, acc)

    # linear bias: B[n]
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight
        bias = self.linear.bias
        N = weight.shape[0]
        K = weight.shape[1]

        if x.dim() == 3:
            B0, M = x.shape[0], x.shape[1]
            flat = x.reshape(B0 * M, K)
            out = torch.empty((B0 * M, N), device=x.device, dtype=x.dtype)
            BM = BN = BK = 32
            grid = (triton.cdiv(B0 * M, BM), triton.cdiv(N, BN))
            _tanh_hardswish_linear_kernel[grid](
                flat, weight, bias, out, B0 * M, N, K,
                BM=BM, BN=BN, BK=BK,
            )
            return out.reshape(B0, M, N)

        M = x.numel() // K
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = BN = BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _tanh_hardswish_linear_kernel[grid](
            x, weight, bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
