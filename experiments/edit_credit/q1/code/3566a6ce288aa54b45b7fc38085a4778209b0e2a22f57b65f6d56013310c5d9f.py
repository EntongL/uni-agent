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

    x_tile = tl.load(x_ptr + i0 + i_off, mask=i_mask, other=0)

    # sign-of-integer elementwise: each id maps to {-1, 0, 1}
    s = tl.where(x_tile > 0, 1, tl.where(x_tile < 0, -1, 0))

    # embedding negative-id wrap: idx = s when s>=0 else V + s
    idx = tl.where(s >= 0, s, V + s)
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

        # power-of-two dim block covering D; the d_off < D mask trims pad lanes
        BLOCK_D = triton.next_power_of_2(D)

        # positions per program: power of two, at least 8, sized so grid stays <= 60000 programs.
        MAX_PROGS = 60000
        req_span = (N + MAX_PROGS - 1) // MAX_PROGS
        BLOCK_I = max(8, triton.next_power_of_2(max(1, req_span)))

        grid = (triton.cdiv(N, BLOCK_I),)
        _sign_embed_gather[grid](
            x_flat,
            self.embedding.weight,
            out,
            N, V, D,
            BLOCK_I=BLOCK_I,
            BLOCK_D=BLOCK_D,
        )

        # restore original leading shape(s): op emits ids-shape plus trailing dim
        out_shape = tuple(x_in.shape) + (D,)
        return out.reshape(out_shape)
