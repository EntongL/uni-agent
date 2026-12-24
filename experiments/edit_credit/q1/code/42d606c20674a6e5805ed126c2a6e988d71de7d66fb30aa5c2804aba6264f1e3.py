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
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Y = X @ W^T  (batch x out_features); return hardshrink(diag(Y)).
    # Each program handles a BLOCK x BLOCK diagonal tile.
    pid = tl.program_id(0)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < diag_len

    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k_start in range(0, in_features, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < in_features
        xv = tl.load(
            x_ptr + offs[:, None] * in_features + offs_k[None, :],
            mask=mask[:, None] & mask_k[None, :],
            other=0.0,
        )
        wv = tl.load(
            w_ptr + offs[:, None] * in_features + offs_k[None, :],
            mask=mask[:, None] & mask_k[None, :],
            other=0.0,
        )
        acc += tl.dot(xv, tl.trans(wv))

    # Diagonal of acc: element (i, i).  Gather per-row via masked max.
    i = tl.arange(0, BLOCK)
    diag_mask = (i[None, :] == i[:, None]) & mask[None, :]
    diag_vals = tl.max(tl.where(diag_mask, acc, float('-inf')), axis=1)

    # hardshrink with default lambda = 1.0
    result = tl.where((diag_vals > 1.0) | (diag_vals < -1.0), diag_vals, 0.0)
    tl.store(out_ptr + offs, result.to(out_ptr.dtype.element_ty), mask=mask)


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
        BLOCK = 32
        BLOCK_K = 64
        grid = ((diag_len + BLOCK - 1) // BLOCK,)
        _linear_diag_hardshrink_kernel[grid](
            x,
            w,
            out,
            in_features,
            out_features,
            diag_len,
            BLOCK=BLOCK,
            BLOCK_K=BLOCK_K,
        )
        return out
