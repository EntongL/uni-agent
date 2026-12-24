import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, WT, B, OUT,
                   M, N, K,
                   stride_xm, stride_xk,
                   stride_wn, stride_wk,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_base = X + offs_m[:, None] * stride_xm
    wt_base = WT + offs_n[:, None] * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_base + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        wt = tl.load(wt_base + offs_k[None, :] * stride_wk,
                     mask=mask_n[:, None] & k_mask[None, :], other=0.0)
        # Dot-product accumulated over K (sequential reduction order).
        acc += tl.sum(x * wt, axis=1)

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_features
        N = self.output_features

        x2d = x.reshape(M, K).contiguous()
        w1t = self.weight1.t().contiguous()
        w2t = self.weight2.t().contiguous()

        hidden = torch.empty((M, H), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32

        grid1 = (triton.cdiv(M, BLOCK_M), triton.cdiv(H, BLOCK_N))
        _linear_kernel[grid1](
            x2d, w1t, self.bias1, hidden,
            M, H, K,
            K, 1,
            H, 1,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        grid2 = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_kernel[grid2](
            hidden, w2t, self.bias2, out,
            M, N, H,
            H, 1,
            N, 1,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        return out
