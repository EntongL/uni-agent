import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_gather(
    x_ptr,
    w_ptr,
    out_ptr,
    N,
    V,
    D,
    BLOCK_I: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    i0 = pid * BLOCK_I

    i_off = tl.arange(0, BLOCK_I)
    d_off = tl.arange(0, BLOCK_D)

    i_mask = i0 + i_off < N

    # load signed integer indices for this tile of positions
    x_tile = tl.load(x_ptr + i0 + i_off, mask=i_mask, other=0)

    # torch.sign semantics on integer tensors: sign(x) in {-1, 0, 1}
    s = tl.where(x_tile > 0, 1, tl.where(x_tile < 0, -1, 0))

    # replicate torch embedding negative-index wrap: idx = s if s>=0 else V + s
    idx = tl.where(s >= 0, s, V + s)
    # clamp to valid row range defensively (sign only yields -1/0/1)
    idx = tl.maximum(tl.minimum(idx, V - 1), 0)

    # 2D gather: out[i, d] = w[idx[i], d]
    row_base = idx[:, None] * D + d_off[None, :]
    mask2d = i_mask[:, None] & (d_off[None, :] < D)
    vals = tl.load(w_ptr + row_base, mask=mask2d, other=0.0)

    out_off = (i0 + i_off)[:, None] * D + d_off[None, :]
    tl.store(out_ptr + out_off, vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self._D = embedding_dim
        self._V = vocab_size

    def forward(self, x):
        x_in = x
        N = x_in.numel()
        D = self._D
        V = self._V
        x_flat = x_in.reshape(-1)

        out = torch.empty((N, D), device=x_in.device, dtype=self.embedding.weight.dtype)

        # choose a power-of-two dim block that covers D
        BLOCK_D = triton.next_power_of_2(D)
        if BLOCK_D > 1024:
            BLOCK_D = 1024

        # positions per program: keep grid modest and under 65535
        BLOCK_I = 8
        # cap total programs
        max_progs = 60000
        progs = (N + BLOCK_I - 1) // BLOCK_I
        while progs * BLOCK_I > N and BLOCK_I > 1 and progs > max_progs:
            BLOCK_I = BLOCK_I * 2
            progs = (N + BLOCK_I - 1) // BLOCK_I
        # if still too many programs, increase BLOCK_I further
        while progs > max_progs and BLOCK_I < 4096:
            BLOCK_I = BLOCK_I * 2
            progs = (N + BLOCK_I - 1) // BLOCK_I

        grid = (triton.cdiv(N, BLOCK_I),)
        _sign_embed_gather[grid](
            x_flat,
            self.embedding.weight,
            out,
            N, V, D,
            BLOCK_I=BLOCK_I,
            BLOCK_D=BLOCK_D,
        )

        # restore original leading shape(s): reference returns embedding(x) with x shape
        out_shape = tuple(x_in.shape) + (D,)
        return out.reshape(out_shape)
