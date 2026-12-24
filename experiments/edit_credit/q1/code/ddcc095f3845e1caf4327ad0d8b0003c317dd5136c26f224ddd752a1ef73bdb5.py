import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gather_or_kernel(
    w_ptr,          # [vocab_size, EDIM] floating point weight
    xi_ptr,         # [N] int64 flattened indices for x
    yi_ptr,         # [N] int64 flattened indices for y
    out_ptr,        # [N, EDIM] bool
    N,              # number of rows (int32)
    EDIM,           # embedding dim (runtime)
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * BLOCK_N
    rows = row0 + tl.arange(0, BLOCK_N)
    rmask = rows < N

    xi = tl.load(xi_ptr + rows, mask=rmask, other=0)
    yi = tl.load(yi_ptr + rows, mask=rmask, other=0)

    d = tl.arange(0, BLOCK_D)
    dmask = d < EDIM

    # 2D offsets [BLOCK_N, BLOCK_D]
    offs_xi = xi[:, None].to(tl.int64) * EDIM
    offs_yi = yi[:, None].to(tl.int64) * EDIM
    offs_d = d[None, :]

    m2d = rmask[:, None] & dmask[None, :]

    wx = tl.load(w_ptr + offs_xi + offs_d, mask=m2d, other=0.0)
    wy = tl.load(w_ptr + offs_yi + offs_d, mask=m2d, other=0.0)

    res = (wx != 0) | (wy != 0)

    out_offs = rows[:, None].to(tl.int64) * EDIM + d[None, :]
    tl.store(out_ptr + out_offs, res, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self._edim = embedding_dim

    def forward(self, x, y):
        w = self.embedding.weight
        edim = self._edim

        x_shape = x.shape
        xf = x.reshape(-1).contiguous()
        yf = y.reshape(-1).contiguous()
        N = xf.numel()

        out_flat = torch.empty((N, edim), dtype=torch.bool, device=w.device)

        if N > 0:
            BLOCK_D = triton.next_power_of_2(edim)
            BLOCK_N = 32
            grid = (triton.cdiv(N, BLOCK_N),)
            _embed_gather_or_kernel[grid](
                w, xf, yf, out_flat,
                N, edim,
                BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
            )

        out = out_flat.reshape(*x_shape, edim)
        return out
