import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_mean_kernel(IDX, W, OUT,
                     seq_length, embedding_dim, inv_seq,
                     BLK_D: tl.constexpr):
    b = tl.program_id(0)
    dti = tl.program_id(1)
    d0 = dti * BLK_D
    offs_d = d0 + tl.arange(0, BLK_D)
    dmask = offs_d < embedding_dim

    base_idx = IDX + b * seq_length

    acc = tl.zeros((BLK_D,), dtype=W.dtype.element_ty)
    for s in range(0, seq_length):
        tok = tl.load(base_idx + s)
        row_ptr = W + tok * embedding_dim + offs_d
        vals = tl.load(row_ptr, mask=dmask, other=0.0)
        acc += vals

    res = acc * inv_seq
    out_ptr = OUT + b * embedding_dim + offs_d
    tl.store(out_ptr, res, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        B, S = x.shape
        D = weight.shape[1]
        dev = x.device

        x_long = x
        if x_long.dtype != torch.int64:
            x_long = x_long.to(torch.int64)

        out = torch.empty((B, D), device=dev, dtype=weight.dtype)

        BLK_D = 128
        grid = (B, triton.cdiv(D, BLK_D))
        _emb_mean_kernel[grid](x_long, weight, out,
                               S, D, 1.0 / S,
                               BLK_D=BLK_D)
        return out
