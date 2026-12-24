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
    # Fused nn.Embedding + nn.ConstantPad1d, flattened to 1D.
    #   emb = W[IDX]                       -> (L, D)
    #   out = ConstantPad1d((PL, PR), v)   -> (L, D, L + PL + PR)
    #   flat = out.reshape(-1)             -> (L * (D + PL + PR),)
    # flat[b*(D+PL+PR) + d*Tp + t] = W[IDX[t], d] if PL <= t < PL + L else pad_value
    b = tl.program_id(0)
    d = tl.program_id(1)
    t0 = tl.program_id(2) * BLOCK_SIZE
    t = t0 + tl.arange(0, BLOCK_SIZE)
    Tp = L + PL + PR
    mask = t < Tp
    src = t - PL
    valid = (src >= 0) & (src < L)
    idx = tl.load(IDX + src, mask=valid, other=0)
    val = tl.load(W + idx * D + d, mask=valid, other=0.0)
    out = tl.where(valid, val, pad_value)
    tl.store(Y + b * (D + PL + PR) + d * Tp + t, out, mask=mask)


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
        D = self.embedding_dim
        L = x.numel()
        PL, PR = self.padding_size
        Tp = L + PL + PR
        W = self.embedding.weight
        y = torch.empty((L * (D + PL + PR),), dtype=W.dtype, device=W.device)
        BLOCK_SIZE = 128
        grid = (L, D, triton.cdiv(Tp, BLOCK_SIZE))
        _embed_pad1d_kernel[grid](x, W, y, L, D, PL, PR, self.padding_value,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return y
