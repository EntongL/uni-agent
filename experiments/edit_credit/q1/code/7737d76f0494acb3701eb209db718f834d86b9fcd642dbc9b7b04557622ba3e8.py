import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    in_features,
    out_features,
    diag_len,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Compute the full linear output Y = X @ W^T  (batch x out_features),
    # then take its diagonal and apply hardshrink.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = n_start + tl.arange(0, BLOCK_N)
    mask_m = offs_m < diag_len
    mask_n = offs_n < out_features

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, in_features, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < in_features
        # x: (BLOCK_M, BLOCK_K)
        xv = tl.load(
            x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        # w: (BLOCK_N, BLOCK_K)
        wv = tl.load(
            w_ptr + offs_n[:, None] * in_features + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        acc += tl.dot(xv, tl.trans(wv))

    # Diagonal of Y: element i is Y[i, i].  For each m in this block, the
    # matching column index is m (global).  Keep the diagonal entries.
    # diag entry for row m is at column m.
    diag_mask = (offs_m == offs_n) & mask_m & mask_n
    # Extract per-row diagonal value where column == row.
    # Build a vector of diagonal values indexed by row.
    diag_vals = tl.sum(
        tl.where(diag_mask, acc, 0.0), axis=1
    )
    # hardshrink with default lambda=1.0
    result = tl.where((diag_vals > 1.0) | (diag_vals < -1.0), diag_vals, 0.0)
    tl.store(out_ptr + offs_m, result.to(out_ptr.dtype.element_ty), mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        w = self.linear.weight
        in_features = self.in_features
        out_features = self.out_features
        batch = x.shape[0]
        diag_len = min(batch, out_features)
        out = torch.empty((diag_len,), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (
            (diag_len + BLOCK_M - 1) // BLOCK_M,
            (out_features + BLOCK_N - 1) // BLOCK_N,
        )
        _linear_diag_hardshrink_kernel[grid](
            x,
            w,
            out,
            in_features,
            out_features,
            diag_len,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
