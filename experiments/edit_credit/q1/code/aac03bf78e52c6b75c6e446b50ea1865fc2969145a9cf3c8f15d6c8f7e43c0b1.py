import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_gemm(x_ptr, w_ptr, bias_ptr, out_ptr,
                        batch_size, in_dim, out_dim,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # ---- softmax over dim=1 (in_dim), with clamp(min=0.0) ----
    x_ptrs = x_ptr + offs_m[:, None] * in_dim + offs_k[None, :]
    x_mask = (offs_m[:, None] < batch_size) & (offs_k[None, :] < in_dim)
    x = tl.load(x_ptrs, mask=x_mask, other=float("-inf"))
    xmax = tl.max(x, 1)
    xexp = tl.exp(x - xmax[:, None])
    denom = tl.sum(xexp, 1)
    denom_safe = tl.where(denom == 0.0, 1.0, denom)
    p = xexp / denom_safe[:, None]
    p = tl.maximum(p, 0.0)  # clamp min=0.0
    pT = tl.trans(p)  # [BLOCK_K, BLOCK_M]

    # ---- gemm: P @ W^T + bias  (W: [out_dim, in_dim]) ----
    w_ptrs = w_ptr + offs_n[:, None] * in_dim + offs_k[None, :]
    w_mask = (offs_n[:, None] < out_dim) & (offs_k[None, :] < in_dim)
    w = tl.load(w_ptrs, mask=w_mask, other=0.0)  # [BLOCK_N, BLOCK_K]
    acc = tl.dot(pT, w)  # [BLOCK_M, BLOCK_N]

    bias_mask = offs_n < out_dim
    bias = tl.load(bias_ptr + offs_n, mask=bias_mask, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * out_dim + offs_n[None, :]
    out_mask = (offs_m[:, None] < batch_size) & (offs_n[None, :] < out_dim)
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        dev = x.device
        w = self.fc.weight.to(dev)
        b = self.fc.bias.to(dev)
        batch_size = x.shape[0]
        in_dim = x.shape[1]
        out_dim = w.shape[0]
        out = torch.empty((batch_size, out_dim), device=dev, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(batch_size, BLOCK_M), triton.cdiv(out_dim, BLOCK_N))
        _softmax_clamp_gemm[grid](
            x, w, b, out,
            batch_size, in_dim, out_dim,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
