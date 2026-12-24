import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(X, IDX, SRC, OUT,
                             C,
                             BLOCK_C: tl.constexpr,
                             K: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    x_ptrs = X + pid_b * C + offs_c
    x = tl.load(x_ptrs, mask=mask_c, other=0.0)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

    # scatter: for each class k, OUT[b, idx[b,k]] = src[b,k]; last k wins.
    # For each column c in this block, find the last k with idx[b,k]==c.
    # Build (BLOCK_C, K) match matrix.
    offs_k = tl.arange(0, K)
    idx = tl.load(IDX + pid_b * K + offs_k, mask=offs_k < K, other=0)  # (K,)
    s = tl.load(SRC + pid_b * K + offs_k, mask=offs_k < K, other=0.0)  # (K,)

    idx_b = tl.broadcast_to(tl.reshape(idx, (1, K)), (BLOCK_C, K))
    c_b = tl.broadcast_to(tl.reshape(offs_c, (BLOCK_C, 1)), (BLOCK_C, K))
    match = (idx_b == c_b) & (offs_k[None, :] < K)  # (BLOCK_C, K)

    k_idx = tl.arange(0, K)[None, :]
    k_sel = tl.where(match, k_idx, -1)
    last_k = tl.max(k_sel, axis=1)  # (BLOCK_C,)

    s_b = tl.broadcast_to(tl.reshape(s, (1, K)), (BLOCK_C, K))
    is_last = (k_idx == last_k[:, None]) & match
    gathered = tl.sum(tl.where(is_last, s_b, 0.0), axis=1)  # (BLOCK_C,)

    out = tl.where(last_k >= 0, gathered, sp)
    out_ptrs = OUT + pid_b * C + offs_c
    tl.store(out_ptrs, out, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        B, C = x.shape
        out = torch.empty_like(x)
        K = triton.next_power_of_2(self.num_classes)
        BLOCK_C = 128
        grid = (B, triton.cdiv(C, BLOCK_C))
        _softplus_scatter_kernel[grid](x, indices, src, out, C,
                                       BLOCK_C=BLOCK_C, K=K)
        return out
