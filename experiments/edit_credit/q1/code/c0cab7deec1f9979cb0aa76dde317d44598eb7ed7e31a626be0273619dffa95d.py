import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_kernel(X, W, OUT, vocab_size, emb_dim, BLOCK_EMB: tl.constexpr):
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_EMB)
    mask_e = offs_e < emb_dim
    xv = tl.load(X + pid)
    # torch.sign semantics: +1 / 0 / -1
    s = tl.where(xv > 0, 1, tl.where(xv < 0, -1, 0))
    # nn.Embedding / torch.embedding wraps negative indices (floor modulo)
    widx = tl.where(s < 0, s + vocab_size, s)
    row = tl.load(W + widx * emb_dim + offs_e, mask=mask_e)
    tl.store(OUT + pid * emb_dim + offs_e, row, mask=mask_e)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size

    def forward(self, x):
        weight = self.embedding.weight  # [vocab_size, emb_dim]
        orig_shape = x.shape
        emb_dim = self.embedding_dim
        vocab_size = self.vocab_size

        xc = x.contiguous()
        ndim = xc.dim()
        if ndim == 0:
            x_flat = xc.reshape(1)
            n_elem = 1
        else:
            x_flat = xc.reshape(-1)
            n_elem = x_flat.numel()

        out_flat = torch.empty((n_elem, emb_dim), device=x.device, dtype=weight.dtype)
        BLOCK_EMB = triton.next_power_of_2(emb_dim)
        _sign_embed_kernel[(n_elem,)](x_flat, weight, out_flat, vocab_size, emb_dim,
                                      BLOCK_EMB=BLOCK_EMB)

        if ndim == 0:
            return out_flat.reshape(emb_dim)
        return out_flat.reshape(*orig_shape, emb_dim)
