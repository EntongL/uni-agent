import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_mean_kernel(idx_ptr, w_ptr, out_ptr,
                     seq_length, embedding_dim,
                     BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    s_offs = tl.arange(0, BLOCK_S)

    idx_base = idx_ptr + pid_b * seq_length
    s_mask = s_offs < seq_length
    idx = tl.load(idx_base + s_offs, mask=s_mask, other=0)

    w_ptrs = w_ptr + idx[:, None] * embedding_dim + d_offs[None, :]
    mask2d = s_mask[:, None]
    vals = tl.load(w_ptrs, mask=mask2d, other=0.0)
    acc = tl.sum(vals, 0)
    acc = acc / seq_length

    d_mask = d_offs < embedding_dim
    out_ptrs = out_ptr + pid_b * embedding_dim + d_offs
    tl.store(out_ptrs, acc, mask=d_mask)


def _npow2_capped(n, cap):
    v = triton.next_power_of_2(int(n))
    if v > cap:
        v = cap
    return v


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
        out = torch.empty((B, D), device=x.device, dtype=weight.dtype)

        BLOCK_D = _npow2_capped(D, 512)
        BLOCK_S = _npow2_capped(S, 1024)

        d_blocks = triton.cdiv(D, BLOCK_D)
        grid = (B, d_blocks)
        _emb_mean_kernel[grid](x, weight, out, S, D,
                               BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D)
        return out
