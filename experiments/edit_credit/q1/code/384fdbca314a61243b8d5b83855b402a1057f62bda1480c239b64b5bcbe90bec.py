import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x, weight, bias, out,
                                 classes, embedding_dim, batch_size,
                                 BLOCK_E: tl.constexpr, BLOCK_B: tl.constexpr):
    # Single program handles all batch elements
    # weight: (embedding_dim, classes), bias: (embedding_dim,)
    # x: (batch_size,) integer indices
    # out: (batch_size, embedding_dim)

    e_off = tl.arange(0, BLOCK_E)
    mask_e = e_off < embedding_dim
    b = tl.load(bias + e_off, mask=mask_e, other=0.0)

    # Load weight transposed view: we want (classes, embedding_dim)
    # weight is (embedding_dim, classes) in memory
    # Load as (BLOCK_E, BLOCK_C) then we need column gather
    BLOCK_C: tl.constexpr = 16
    c_off = tl.arange(0, BLOCK_C)
    mask_c = c_off < classes
    # Load weight: (BLOCK_E, BLOCK_C) where weight[e, c]
    w = tl.load(weight + e_off[:, None] * classes + c_off[None, :],
                mask=mask_e[:, None] & mask_c[None, :], other=0.0)
    # w: (BLOCK_E, BLOCK_C)

    # Process batch in blocks
    b_off = tl.arange(0, BLOCK_B)
    # Load indices: (BLOCK_B,)
    idx = tl.load(x + b_off, mask=b_off < batch_size, other=0)
    # idx: (BLOCK_B,)

    # For each batch element, we need w[:, idx[b]] for all e
    # out[b, e] = max(w[e, idx[b]] + bias[e], 0)
    # Create a mask for gathering: (BLOCK_E, BLOCK_B)
    # gather_mask[e, b] = (c_off == idx[b]) -- but c_off is (BLOCK_C,)
    # We need: for each b, select column idx[b] from w
    # result[b, e] = sum_c(w[e, c] * (c == idx[b]))
    # Let's compute: (BLOCK_B, BLOCK_E) output
    # w_t: (BLOCK_C, BLOCK_E) = transpose of w
    w_t = tl.trans(w)  # (BLOCK_C, BLOCK_E)
    # For each b: out[b, e] = w_t[idx[b], e] + b[e]
    # We can use: sum over c of (w_t[c, e] * (c == idx[b]))
    # match: (BLOCK_B, BLOCK_C) where match[b, c] = (c == idx[b])
    match = (c_off[:, None] == idx[None, :])  # (BLOCK_C, BLOCK_B)
    # selected: (BLOCK_C, BLOCK_E) @ (BLOCK_C, BLOCK_B) -> no
    # selected[b, e] = sum_c(w_t[c, e] * match[c, b])
    # = w_t^T * match where w_t is (BLOCK_C, BLOCK_E)
    # result = tl.dot(match, w_t) -- (BLOCK_B, BLOCK_C) @ (BLOCK_C, BLOCK_E) = (BLOCK_B, BLOCK_E)
    # But BLOCK_C=16 might be too small for dot
    # Let's just do elementwise:
    # result[b, e] = sum_c(match[c, b] * w_t[c, e])
    # = tl.sum(match[:, :, None] * w_t[:, None, :], axis=0) -- (BLOCK_B, BLOCK_E)
    result = tl.sum(tl.where(match[:, :, None], w_t[:, None, :], 0.0), axis=0)
    # result: (BLOCK_B, BLOCK_E)
    result = tl.maximum(result + b[None, :], 0.0)
    tl.store(out + b_off[:, None] * embedding_dim + e_off[None, :], result,
             mask=(b_off < batch_size)[:, None] & mask_e[None, :])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        x = x.to(self.linear.weight.device)
        out = torch.empty((x.shape[0], self.embedding_dim),
                          device=self.linear.weight.device, dtype=self.linear.weight.dtype)
        _one_hot_linear_relu_kernel[(1,)](
            x, self.linear.weight, self.linear.bias, out,
            self.classes, self.embedding_dim, x.shape[0],
            BLOCK_E=512, BLOCK_B=32,
        )
        return out
