import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_softmax_full_kernel(
    x_ptr, y_ptr, out_ptr,
    B, E, H, W,
    dim, eps,
    BLOCK_E: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # x, y: (B, E, H, W). cosine_similarity over dim=1 (E) -> (B, H, W).
    # softmax over dim=1 of (B, H, W) i.e. over H.
    # For each (b, w): compute sim[b, h, w] for all h, then softmax over h.
    b = tl.program_id(0)
    w = tl.program_id(1)

    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    x_num = tl.zeros((BLOCK_H,), dtype=tl.float32)
    x_den = tl.zeros((BLOCK_H,), dtype=tl.float32)
    y_den = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for e0 in range(0, E, BLOCK_E):
        e = e0
        # For this single e, load x[b, e, h, w] and y[b, e, h, w] over h.
        ptr = (b * E + e) * (H * W) + w
        xv = tl.load(x_ptr + ptr + h_offs * W, mask=h_mask, other=0.0)
        yv = tl.load(y_ptr + ptr + h_offs * W, mask=h_mask, other=0.0)
        x_num += xv * yv
        x_den += xv * xv
        y_den += yv * yv

    x_norm = tl.sqrt(x_den + eps)
    y_norm = tl.sqrt(y_den + eps)
    similarity = x_num / (x_norm * y_norm)
    similarity = tl.where(h_mask, similarity, float('-inf'))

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
        grid = (B, W)
        _cosine_softmax_full_kernel[grid](
            x, y, out,
            B, E, H, W,
            self.dim, self.eps,
            BLOCK_E=1,
            BLOCK_H=32,
        )
        return out
