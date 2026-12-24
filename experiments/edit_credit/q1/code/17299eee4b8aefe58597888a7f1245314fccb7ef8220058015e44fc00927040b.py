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

    # 1-D index tensors (only used for masked loads)
    i_r = row0 + tl.arange(0, BM)
    i_c = col0 + tl.arange(0, BE)

    # Build genuine (BM, BE) index tiles via reshape; no 1-D/2-D mixing in any op.
    # R[r, e] = r ; C[r, e] = e
    Rr = tl.full((BM,), row0, tl.int32) + tl.arange(0, BM)
    R = tl.reshape(tl.full((BM, 1), Rr, tl.int32), (BM, BE))
    Ce = tl.full((1, BE), col0, tl.int32) + tl.arange(0, BE)[None, :]
    C = tl.reshape(tl.full((1, BE), Ce, tl.int32), (BM, BE))

    row_mask = i_r < B
    col_mask = i_c < E
    fm_r = tl.reshape(tl.full((BM, 1), row_mask, tl.int1), (BM, BE))
    fm_c = tl.reshape(tl.full((1, BE), col_mask, tl.int1), (BM, BE))
    full_mask = fm_r & fm_c

    # class index per row k[r], expanded to (BM, BE) tile K
    k1 = tl.load(Xp + i_r, mask=row_mask, other=0).to(tl.int32)   # (BM,)
    K = tl.reshape(tl.full((BM, 1), k1, tl.int32), (BM, BE))
    Kf = K.to(tl.float32)

    # gather W[k, e] from (E, C) row-major flat index k*E + e
    w_idx = K * E + C
    w = tl.load(Wp + w_idx, mask=full_mask, other=0.0)
    # bias tile indexed by e
    b = tl.load(Bp + C, mask=full_mask, other=0.0)

    y = Kf * w + b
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
