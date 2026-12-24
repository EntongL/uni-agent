import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_round_kernel(weight_ptr, idx_ptr, out_ptr,
                            embedding_dim,
                            BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)

    idx = tl.load(idx_ptr + row)
    wbase = weight_ptr + idx.to(tl.int64) * embedding_dim

    d = col * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < embedding_dim
    vals = tl.load(wbase + d, mask=mask)
    tl.store(out_ptr + row * embedding_dim + d, tl.round(vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        emb_dim = weight.shape[1]
        x = x.reshape(-1)
        n = x.shape[0]
        out = torch.empty((n, emb_dim), dtype=weight.dtype, device=weight.device)
        if n == 0:
            return out
        x = x.contiguous()
        weight = weight.contiguous()

        BLOCK_D = 128
        grid = (n, triton.cdiv(emb_dim, BLOCK_D))
        _embedding_round_kernel[grid](weight, x, out, emb_dim, BLOCK_D=BLOCK_D)
        return out
