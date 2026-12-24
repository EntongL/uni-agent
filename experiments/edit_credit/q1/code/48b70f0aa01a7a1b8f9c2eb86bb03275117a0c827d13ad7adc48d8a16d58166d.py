import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_pad1d_kernel(IDX, W, Y,
                        L, D,
                        PL, PR,
                        pad_value,
                        BLOCK_SIZE: tl.constexpr):
    # Fused nn.Embedding + nn.ConstantPad1d.
    #   emb = W[IDX]                       -> (L, D)
    #   out = ConstantPad1d((PL, PR), v)   -> (L, D + PL + PR)
    # out[l, c] = W[IDX[l], c - PL] if PL <= c < PL + D else pad_value
    l = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_SIZE
    c = c0 + tl.arange(0, BLOCK_SIZE)
    Dp = D + PL + PR
    mask = c < Dp
    src = c - PL
    valid = (src >= 0) & (src < D)
    idx = tl.load(IDX + l, mask=mask, other=0)
    val = tl.load(W + idx * D + src, mask=valid, other=0.0)
    out = tl.where(valid, val, pad_value)
    tl.store(Y + l * Dp + c, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_size, padding_value):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_size = tuple(padding_size)
        self.padding_value = padding_value
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        L = x.numel()
        D = self.embedding_dim
        PL, PR = self.padding_size
        Dp = D + PL + PR
        W = self.embedding.weight
        y = torch.empty((L, Dp), dtype=W.dtype, device=W.device)
        BLOCK_SIZE = 128
        grid = (L, triton.cdiv(Dp, BLOCK_SIZE))
        _embed_pad1d_kernel[grid](x, W, y, L, D, PL, PR, self.padding_value,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return y
