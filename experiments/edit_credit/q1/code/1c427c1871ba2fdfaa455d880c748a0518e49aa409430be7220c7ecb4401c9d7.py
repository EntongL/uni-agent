import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_mean_kernel(idx_ptr, w_ptr, out_ptr,
                     seq_length, embedding_dim,
                     BLOCK_E: tl.constexpr):
    b = tl.program_id(0)
    e_block = tl.program_id(1)

    e_offs = e_block * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < embedding_dim

    base_w = w_ptr + e_offs  # (BLOCK_E,) for weight[0, e_offs]

    acc = tl.zeros((BLOCK_E,), dtype=w_ptr.dtype.element_ty)
    idx_row = idx_ptr + b * seq_length
    for s in tl.range(0, seq_length):
        idx = tl.load(idx_row + s)  # scalar index
        w_row = base_w + idx * embedding_dim
        vals = tl.load(w_row, mask=e_mask, other=0.0)
        acc += vals

    acc = acc / tl.cast(seq_length, acc.dtype)
    out_row = out_ptr + b * embedding_dim + e_offs
    tl.store(out_row, acc, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        batch_size, seq_length = x.shape
        embedding_dim = weight.shape[1]
        x = x.contiguous()
        weight_c = weight.contiguous()

        out = torch.empty((batch_size, embedding_dim), device=x.device, dtype=weight_c.dtype)

        BLOCK_E = 128
        # mask dim tiling
        e_blocks = triton.cdiv(embedding_dim, BLOCK_E)
        grid = (batch_size, e_blocks)
        _emb_mean_kernel[grid](x, weight_c, out,
                               seq_length, embedding_dim,
                               BLOCK_E=BLOCK_E)
        return out
