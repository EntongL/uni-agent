import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_round_kernel(emb_ptr, idx_ptr, out_ptr,
                            dim, n_tok,
                            BLK_IDX: tl.constexpr, BLK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    idx0 = pid * BLK_IDX
    offs_i = idx0 + tl.arange(0, BLK_IDX)
    offs_d = tl.arange(0, BLK_DIM)
    mask_i = offs_i < n_tok
    row = tl.load(idx_ptr + offs_i, mask=mask_i, other=0)
    row = tl.maximum(row, 0)
    row = tl.minimum(row, dim - 1)
    offs2d = row[:, None] * dim + offs_d[None, :]
    vals = tl.load(emb_ptr + offs2d, mask=mask_i[:, None], other=0.0)
    # torch.round == round-half-to-even (CPU ground truth: 0.5->0, 1.5->2, 2.5->2,
    # 3.5->4, -1.5->-2, -2.5->-2, -0.5->-0). Exact fp16 integer-valued rounding.
    r = tl.round(vals)
    tl.store(out_ptr + offs2d, r, mask=mask_i[:, None])


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        emb = self.embedding.weight
        x = x.contiguous()
        out = torch.empty(x.shape + (self.embedding_dim,), dtype=emb.dtype, device=emb.device)
        n_tok = out.numel() // self.embedding_dim
        if n_tok > 0:
            dim = self.embedding_dim
            BLK_DIM = triton.next_power_of_2(dim)
            BLK_IDX = 8
            grid = (triton.cdiv(n_tok, BLK_IDX),)
            _embedding_round_kernel[grid](emb, x, out, dim, n_tok,
                                          BLK_IDX=BLK_IDX, BLK_DIM=BLK_DIM)
        return out
