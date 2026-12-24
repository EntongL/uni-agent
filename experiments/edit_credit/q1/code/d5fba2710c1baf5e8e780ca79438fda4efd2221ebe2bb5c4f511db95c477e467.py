import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_lor_kernel(
    x_ptr, y_ptr, w_ptr, out_ptr,
    N, D, V,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < N

    # per-row gathered indices
    ix = tl.load(x_ptr + rows, mask=rmask, other=0)  # [BLOCK_R]
    iy = tl.load(y_ptr + rows, mask=rmask, other=0)  # [BLOCK_R]

    # row base offsets into weight [V, D]
    bx = ix.to(tl.int64) * D  # [BLOCK_R]
    by = iy.to(tl.int64) * D  # [BLOCK_R]

    dcols = tl.arange(0, BLOCK_D)
    dmask = dcols < D

    omask = rmask[:, None] & dmask[None, :]
    orow = rows.to(tl.int64) * D

    # logical_or over the two gathered embedding rows across all D columns.
    # D may exceed BLOCK_D, so loop column tiles.
    d0 = 0
    while d0 < D:
        cd = d0 + dcols
        cmask = (cd < D)[None, :] & rmask[:, None]
        wx = tl.load(w_ptr + bx[:, None] + cd[None, :], mask=cmask, other=0.0)
        wy = tl.load(w_ptr + by[:, None] + cd[None, :], mask=cmask, other=0.0)
        res = (wx != 0.0) | (wy != 0.0)
        tl.store(out_ptr + orow[:, None] + cd[None, :], res, mask=cmask)
        d0 += BLOCK_D


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x, y):
        weight = self.embedding.weight  # [V, D] float
        D = self.embedding_dim
        V = self.vocab_size
        x = x.reshape(-1)
        y = y.reshape(-1)
        N = x.numel()

        out = torch.empty((N, D), device=x.device, dtype=torch.bool)
        if N == 0:
            return out

        BLOCK_D = triton.next_power_of_2(D)
        # cap tile so 2D program shape stays sane for large D
        if BLOCK_D > 256:
            BLOCK_D = 256
        BLOCK_R = 8
        grid = (triton.cdiv(N, BLOCK_R),)
        _emb_lor_kernel[grid](
            x, y, weight, out,
            N, D, V,
            BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D,
        )
        return out
