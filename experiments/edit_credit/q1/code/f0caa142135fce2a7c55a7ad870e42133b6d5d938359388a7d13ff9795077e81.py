import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_relinear_kernel(Xp, Wp, Bp, Yp,
                             B, E,
                             BM: tl.constexpr, BE: tl.constexpr):
    row0 = tl.program_id(0) * BM
    col0 = tl.program_id(1) * BE

    row_off = row0 + tl.arange(0, BM)
    col_off = col0 + tl.arange(0, BE)

    row_mask = row_off < B
    col_mask = col_off < E

    x = tl.load(Xp + row_off, mask=row_mask, other=0)          # (BM,) int
    x32 = x.to(tl.float32)

    # gather W[k, e] from (E, C) row-major flat index k*E + e
    w_idx = x.to(tl.int32) * E + col_off                       # broadcast (BM, BE)
    w = tl.load(Wp + w_idx, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
    b = tl.load(Bp + col_off, mask=col_mask, other=0.0)        # (BE,)

    y = x32 * w + b                                            # broadcast (BM, BE)
    y = tl.maximum(y, 0.0)
    tl.store(Yp + row_off * E + col_off, y,
             mask=row_mask[:, None] & col_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self.C = classes
        self.E = embedding_dim

    def forward(self, x):
        lin = self.seq[0]
        w = lin.weight  # (E, C)
        b = lin.bias    # (E,)
        B = x.shape[0]
        E = self.E

        y = torch.empty((B, E), dtype=torch.float32, device=x.device)
        BM = 8
        BE = 64
        grid = (triton.cdiv(B, BM), triton.cdiv(E, BE))
        _one_hot_relinear_kernel[grid](x, w, b, y, B, E, BM=BM, BE=BE)
        return y
