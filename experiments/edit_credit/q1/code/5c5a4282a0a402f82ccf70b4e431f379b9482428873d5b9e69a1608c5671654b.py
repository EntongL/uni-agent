import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mean_kernel(idx_ptr, weight_ptr, out_ptr,
                           seq_length, embedding_dim,
                           BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < embedding_dim

    # indices for this batch: load seq_length indices
    # We'll loop over sequence in blocks of BLOCK_S
    acc = tl.zeros((BLOCK_D,), dtype=weight_ptr.dtype.element_ty)
    cnt = 0.0

    s_base = pid_b * seq_length
    for s_start in range(0, seq_length, BLOCK_S):
        s_offs = s_start + tl.arange(0, BLOCK_S)
        s_mask = s_offs < seq_length
        idx = tl.load(idx_ptr + s_base + s_offs, mask=s_mask, other=0)
        # gather weight rows: idx shape (BLOCK_S,), d_offs (BLOCK_D,)
        # weight[idx, d] -> shape (BLOCK_S, BLOCK_D)
        w_ptrs = weight_ptr + idx[:, None] * embedding_dim + d_offs[None, :]
        w = tl.load(w_ptrs, mask=s_mask[:, None] & d_mask[None, :], other=0.0)
        # sum over sequence axis
        acc += tl.sum(w, 0)
        cnt += tl.sum(s_mask.to(weight_ptr.dtype.element_ty), 0)

    # mean over valid sequence elements
    res = acc / cnt
    out_ptrs = out_ptr + pid_b * embedding_dim + d_offs
    tl.store(out_ptrs, res, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        batch_size, seq_length = x.shape
        embedding_dim = self._embedding_dim
        out = torch.empty((batch_size, embedding_dim), device=x.device, dtype=weight.dtype)

        BLOCK_D = triton.next_power_of_2(embedding_dim)
        if BLOCK_D > 512:
            BLOCK_D = 512
        # choose BLOCK_S
        BLOCK_S = 16
        if seq_length <= BLOCK_S:
            BLOCK_S = triton.next_power_of_2(max(seq_length, 1))

        d_blocks = triton.cdiv(embedding_dim, BLOCK_D)
        grid = (batch_size, d_blocks)
        _embedding_mean_kernel[grid](x, weight, out,
                                     seq_length, embedding_dim,
                                     BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D)
        return out
