import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # F.selu default: alpha=1.0, scale=1.0507009873554804934193349852946
    alpha = 1.0
    scale = 1.0507009873554804934193349852946

    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K] (PyTorch Linear weight); load transposed tile [BLOCK_K, BLOCK_N]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, w)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(B_ptr + offs_n)
    acc += b[None, :]

    # selu
    acc = tl.where(acc > 0.0, scale * acc, alpha * (tl.exp(acc) - 1.0))

    # mean over N (dim=1)
    out = tl.sum(acc, axis=1) / N
    out_ptrs = OUT_ptr + offs_m
    tl.store(out_ptrs, out, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        W = self.linear.weight  # [N, K]
        B = self.linear.bias    # [N]
        out = torch.empty(M, device=x.device, dtype=torch.float32)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M),)
        _selu_linear_mean_kernel[grid](
            x, W, B, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
