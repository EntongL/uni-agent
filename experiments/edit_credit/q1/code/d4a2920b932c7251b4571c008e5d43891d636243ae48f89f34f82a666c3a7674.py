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

    # (BM,) 1-D index tensors
    i_r = row0 + tl.arange(0, BM)
    i_c = col0 + tl.arange(0, BE)

    # explicit (BM, BE) index tiles: R[r, e] = r ; C[r, e] = e
    R = (i_r == tl.full((BE,), 0, tl.int32)[:, None]).to(tl.int32) * i_r[:, None]
    C = (i_c == tl.full((BM,), 0, tl.int32)[:, None]).to(tl.int32) * i_c[None, :]

    row_mask = i_r < B
    col_mask = i_c < E
    full_mask = row_mask[:, None] & col_mask[None, :]

    # class index per row, expanded to (BM, BE)
    k = tl.load(Xp + i_r, mask=row_mask, other=0).to(tl.int32)
    kT = (k == tl.full((BE,), 0, tl.int32)[:, None]).to(tl.int32) * k[:, None]
    kF = (kT == tl.full((BE,), 0, tl.int32)[:, None]).to(tl.float32) * k[:, None].to(tl.float32)

    # gather W[k, e] from (E, C) row-major flat index k*E + e
    w_idx = kT * E + C
    w = tl.load(Wp + w_idx, mask=full_mask, other=0.0)
    # bias tile (BM, BE) indexed by e
    b_idx = C
    b = tl.load(Bp + b_idx, mask=full_mask, other=0.0)

    y = kF * w + b
    y = tl.maximum(y, tl.full((BM, BE), 0.0, tl.float32))

    # output index r*E + e
    out_idx = R * E + C
    tl.store(Yp + out_idx, y, mask=full_mask)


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
