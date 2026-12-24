import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_softmax_kernel(
    x_ptr, y_ptr, out_ptr,
    B, E, H, W,
    dim, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (b, e) row of length H*W.
    b = tl.program_id(0)
    e = tl.program_id(1)

    n = H * W
    base = (b * E + e) * n

    # Load the full row for x and y.
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + base + offs, mask=mask, other=0.0)

    # Cosine similarity along dim (the H*W axis for this row).
    # dim is the reduction axis; here we reduce over the row.
    x_norm = tl.sqrt(tl.sum(x * x, axis=0) + eps)
    y_norm = tl.sqrt(tl.sum(y * y, axis=0) + eps)
    dot = tl.sum(x * y, axis=0)
    similarity = dot / (x_norm * y_norm)

    # Softmax over the same axis. Since similarity is a scalar per (b,e),
    # softmax over a single element is 1.0. But the reference reduces over
    # dim=1 (embed_dim), producing a tensor of shape (B, H, W).
    # We handle that in the outer kernel instead.
    tl.store(out_ptr + b * E + e, similarity)


@triton.jit
def _cosine_softmax_full_kernel(
    x_ptr, y_ptr, out_ptr,
    B, E, H, W,
    dim, eps,
    BLOCK: tl.constexpr,
):
    # Reference: cosine_similarity over dim=1 (embed_dim=E),
    # producing shape (B, H, W). Then softmax over dim=1 of that result,
    # i.e. softmax over the H*W flattened axis? No: dim=1 of (B,H,W) is H.
    #
    # x, y have shape (B, E, H, W). cosine_similarity(dim=1) reduces over E,
    # giving (B, H, W). Softmax(dim=1) on (B, H, W) reduces over H.
    #
    # So for each (b, w): similarity[b, h, w] = sum_e x[b,e,h,w]*y[b,e,h,w]
    #   / (sqrt(sum_e x^2 + eps) * sqrt(sum_e y^2 + eps))
    # Then softmax over h: out[b,h,w] = exp(sim[b,h,w]) / sum_h' exp(sim[b,h',w])

    b = tl.program_id(0)
    w = tl.program_id(1)

    # We need to compute similarity for all h in [0, H), then softmax over h.
    # H = 32, fits in a block.
    h_offs = tl.arange(0, BLOCK)
    h_mask = h_offs < H

    # Accumulate over E for each h.
    # x[b, e, h, w] layout: stride for e is H*W, for h is W, for w is 1.
    # For fixed b, w: x[b, e, h, w] = x_ptr[(b*E + e)*H*W + h*W + w]
    # We loop over e in chunks.
    x_num = tl.zeros((BLOCK,), dtype=tl.float32)
    x_den = tl.zeros((BLOCK,), dtype=tl.float32)
    y_num = tl.zeros((BLOCK,), dtype=tl.float32)
    y_den = tl.zeros((BLOCK,), dtype=tl.float32)

    for e0 in range(0, E, BLOCK):
        e_offs = e0 + tl.arange(0, BLOCK)
        e_mask = e_offs < E
        # shape (BLOCK_e, BLOCK_h)
        ptrs = (b * E + e_offs[:, None]) * (H * W) + h_offs[None, :] * W + w
        m2d = e_mask[:, None] & h_mask[None, :]
        xv = tl.load(x_ptr + ptrs, mask=m2d, other=0.0)
        yv = tl.load(y_ptr + ptrs, mask=m2d, other=0.0)
        x_num += tl.sum(xv * yv, axis=0)
        x_den += tl.sum(xv * xv, axis=0)
        y_den += tl.sum(yv * yv, axis=0)

    x_norm = tl.sqrt(x_den + eps)
    y_norm = tl.sqrt(y_den + eps)
    similarity = x_num / (x_norm * y_norm)
    similarity = tl.where(h_mask, similarity, float('-inf'))

    # Softmax over h.
    m = tl.max(similarity, axis=0)
    exp_s = tl.exp(similarity - m)
    exp_s = tl.where(h_mask, exp_s, 0.0)
    out = exp_s / tl.sum(exp_s, axis=0)

    tl.store(out_ptr + (b * H + h_offs) * W + w, out, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y):
        B, E, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK = 32
        grid = (B, W)
        _cosine_softmax_full_kernel[grid](
            x, y, out,
            B, E, H, W,
            self.dim, self.eps,
            BLOCK=BLOCK,
        )
        return out
