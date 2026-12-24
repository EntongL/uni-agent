import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    X, W, B, OUT,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # torch F.selu defaults
    alpha = 1.6732632423543772840177697517587
    scale = 1.0507009873554804934193349852946

    pid_m = tl.program_id(0)

    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    offs_k = tl.arange(0, BK)

    # Accumulate the selu-summed value over all N outputs for each row.
    total = tl.zeros((BM,), dtype=tl.float32)

    for n0 in range(0, N, BN):
        offs_n = n0 + tl.arange(0, BN)

        # X tile: (BM, BK) from X[m, k]
        x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        # W tile: (BK, BN) from W[n, k]; k on rows, n on cols (no transpose)
        w_ptrs = W + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            mask_k = offs_k < K
            x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=mask_k[:, None], other=0.0)
            acc = tl.dot(x, w, acc)
            x_ptrs += BK * stride_xk
            w_ptrs += BK * stride_wk

        b = tl.load(B + offs_n)
        acc += b[None, :]

        # selu elementwise
        acc = tl.where(acc > 0.0, scale * acc, alpha * (tl.exp(acc) - 1.0))

        total += tl.sum(acc, axis=1)  # (BM,)

    out = total / N
    out_ptrs = OUT + offs_m * stride_om
    tl.store(out_ptrs, out, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        dev = x.device

        x32 = x.to(torch.float32).contiguous()
        w = self.linear.weight.to(torch.float32).contiguous()
        b = self.linear.bias.to(torch.float32).contiguous()

        out = torch.empty((M,), device=dev, dtype=torch.float32)

        BM, BN, BK = 16, 64, 64
        _selu_linear_mean_kernel[(triton.cdiv(M, BM),)](
            x32, w, b, out, M, N, K,
            x32.stride(0), x32.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0),
            BM=BM, BN=BN, BK=BK,
        )

        return out
