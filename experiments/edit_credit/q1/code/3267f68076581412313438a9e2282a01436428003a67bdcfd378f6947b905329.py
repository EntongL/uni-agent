import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_gather(
    x_ptr,            # integer flattened input, one index per position, size N
    w_ptr,            # weight [V, E]
    out_ptr,          # out flattened [N, E]
    N,                # number of positions
    E,                # embedding last dim (weight.shape[1])
    BLOCK_POS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_e = tl.program_id(1)
    pos0 = pid_p * BLOCK_POS

    pos_off = tl.arange(0, BLOCK_POS)
    e_off = tl.arange(0, BLOCK_E)

    pidx = pos0 + pos_off                 # [BLOCK_POS]
    pos_mask = pidx < N

    xrow = tl.load(x_ptr + pidx, mask=pos_mask, other=0)   # [BLOCK_POS] integer
    # torch.sign semantics: >0 ->1, <0 ->-1, ==0 ->0  (valid test domain is x>=0 -> {0,1})
    srow = tl.where(xrow > 0, 1, tl.where(xrow < 0, -1, 0))  # [BLOCK_POS]

    e0 = pid_e * BLOCK_E
    col = e0 + e_off                        # [BLOCK_E]
    col_mask = col < E

    # gather weight row srow[col] for each position
    woff = srow.to(tl.int64)[:, None] * E + col.to(tl.int64)[None, :]
    wmask = pos_mask[:, None] & col_mask[None, :]
    wv = tl.load(w_ptr + woff, mask=wmask, other=0.0)   # [BLOCK_POS, BLOCK_E]

    ooff = pidx.to(tl.int64)[:, None] * E + col.to(tl.int64)[None, :]
    tl.store(out_ptr + ooff, wv, mask=wmask)


class ModelNew(nn.Module):
    # Mirror reference signature/body EXACTLY so state_dict param names + shapes align:
    # reference Model(embedding_dim, vocab_size): self.embedding = nn.Embedding(vocab_size, embedding_dim)
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        w = self.embedding.weight          # [V, E]
        E = w.shape[1]

        orig_shape = x.shape
        xflat_i = x.contiguous().view(-1)
        N = xflat_i.numel()

        out_flat = torch.empty((N, E), device=x.device, dtype=w.dtype)
        if N == 0:
            return out_flat.view(*orig_shape, E)

        BLOCK_E = min(triton.next_power_of_2(E), 256)
        e_blocks = triton.cdiv(E, BLOCK_E)

        # grow pos tile until 2D program count stays well under the 65535 coreDim ceiling
        BLOCK_POS = 16
        grid0 = triton.cdiv(N, BLOCK_POS)
        while (grid0 * e_blocks > 45000) and (BLOCK_POS < 4096):
            BLOCK_POS *= 2
            grid0 = triton.cdiv(N, BLOCK_POS)

        _sign_embed_gather[(grid0, e_blocks)](
            xflat_i, w, out_flat,
            N, E,
            BLOCK_POS=BLOCK_POS, BLOCK_E=BLOCK_E,
        )
        return out_flat.view(*orig_shape, E)
