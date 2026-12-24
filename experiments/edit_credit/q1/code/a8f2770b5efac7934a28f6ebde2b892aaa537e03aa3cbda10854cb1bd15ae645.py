import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_kernel(X, W, OUT,
                       emb_dim,
                       vocab_size,
                       BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    # one program per flattened index position
    idx_val = tl.load(X + pid)
    pos = (idx_val > 0).to(tl.int32)
    neg = (idx_val < 0).to(tl.int32)
    sgn = pos - neg  # int32 in {-1, 0, 1}, matches torch.sign

    # PyTorch embedding wraps negative indices around to the tail
    row = tl.where(sgn >= 0, sgn, vocab_size + sgn)

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < emb_dim
    vals = tl.load(W + row * emb_dim + offs_e, mask=mask_e)
    tl.store(OUT + pid * emb_dim + offs_e, vals, mask=mask_e)


class ModelNew(nn.Module):
    # Match reference Model.__init__ positional order exactly: (embedding_dim, vocab_size)
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        # reference builds nn.Embedding(vocab_size, embedding_dim)
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self._emb_dim = embedding_dim
        self._vocab_size = vocab_size

    def forward(self, x):
        W = self.embedding.weight
        emb_dim = self._emb_dim
        vocab_size = self._vocab_size

        x_flat = x.contiguous()
        n_idx = x_flat.numel()
        out_shape = tuple(x.shape) + (emb_dim,)
        OUT = torch.empty(out_shape, dtype=W.dtype, device=W.device)

        if n_idx > 0:
            # emb_dim is a positive int; next_power_of_2(emb_dim) is already >= 1
            BLOCK_E = triton.next_power_of_2(emb_dim)
            _sign_embed_kernel[(n_idx,)](
                x_flat, W, OUT,
                emb_dim, vocab_size,
                BLOCK_E=BLOCK_E,
            )
        return OUT
