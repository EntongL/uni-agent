import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_mean_kernel(idx_ptr, w_ptr, out_ptr,
                     SEQ_LEN, EMBED_DIM, inv_s,
                     BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1)
    d_off = d * BLOCK_D + tl.arange(0, BLOCK_D)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for s in tl.range(0, SEQ_LEN):
        idx = tl.load(idx_ptr + b * SEQ_LEN + s)
        wrow = w_ptr + idx.to(tl.int64) * EMBED_DIM
        vals = tl.load(wrow + d_off).to(tl.float32)
        acc += vals
    acc = acc * inv_s
    tl.store(out_ptr + b * EMBED_DIM + d_off, acc.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        weight = self.embedding.weight
        B = x.shape[0]
        S = x.shape[1]
        D = self._embedding_dim
        dev = x.device

        out = torch.empty((B, D), device=dev, dtype=weight.dtype)

        BLOCK_D = 64
        num_d_blocks = triton.cdiv(D, BLOCK_D)
        inv_s = 1.0 / float(S)
        _emb_mean_kernel[(B, num_d_blocks)](
            x, weight, out,
            S, D, inv_s,
            BLOCK_D=BLOCK_D,
        )
        return out
