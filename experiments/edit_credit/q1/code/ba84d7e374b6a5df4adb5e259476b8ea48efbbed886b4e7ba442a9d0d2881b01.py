import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_tile(
    X, W, Out,
    M, E, VOCAB,
    BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_e = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    mask_m = offs_m < M
    mask_e = offs_e < E
    mask2 = mask_m[:, None] & mask_e[None, :]

    # gather flattened signed-index source values
    xv = tl.load(X + offs_m, mask=mask_m, other=0)
    # torch.sign elementwise in-register
    s = tl.where(xv > 0, 1, tl.where(xv < 0, -1, 0))
    # PyTorch embedding negative-index wrap: -1 -> VOCAB-1, 0 -> 0, 1 -> 1
    idx = tl.where(s < 0, VOCAB - 1, s)

    # W row-major (VOCAB, E); gather selected row per m across column tile offs_e
    wrow = idx.to(tl.int64) * E
    wptrs = wrow[:, None] + offs_e[None, :]
    wvals = tl.load(W + wptrs, mask=mask2, other=0.0)

    orow = offs_m.to(tl.int64) * E
    optrs = orow[:, None] + offs_e[None, :]
    tl.store(Out + optrs, wvals, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        # identical construction / parameter names to reference Model
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight            # shape (VOCAB, E)
        VOCAB = weight.shape[0]
        E = weight.shape[1]

        x_in = x.contiguous()
        M = x_in.numel()
        out_shape = tuple(x_in.shape) + (E,)
        out = torch.empty(out_shape, device=x_in.device, dtype=weight.dtype)

        # fixed power-of-two tiles; column axis tiled by cdiv(E, BLOCK_E)
        BLOCK_M = 32
        BLOCK_E = 64
        grid_m = (M + BLOCK_M - 1) // BLOCK_M
        grid_e = (E + BLOCK_E - 1) // BLOCK_E
        _sign_embed_tile[(grid_m, grid_e)](
            x_in, weight, out,
            M, E, VOCAB,
            BLOCK_M=BLOCK_M, BLOCK_E=BLOCK_E,
        )
        return out
