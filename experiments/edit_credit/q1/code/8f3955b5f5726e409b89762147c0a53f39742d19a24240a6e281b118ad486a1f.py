import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fullrow_sum_kernel(weight_ptr, x_ptr, target_ptr, out_ptr, BLOCK_DIM: tl.constexpr):
    idx = tl.load(x_ptr)
    d_off = tl.arange(0, BLOCK_DIM)
    emb = tl.load(weight_ptr + idx * 16 + d_off)
    tgt = tl.load(target_ptr + d_off)
    tl.store(out_ptr, tl.sum((emb - tgt) * (emb - tgt)))


@triton.jit
def _finalize_kernel(out_ptr, target_ptr, weight_ptr, x_ptr, BLOCK_DIM: tl.constexpr):
    idx = tl.load(x_ptr)
    d_off = tl.arange(0, BLOCK_DIM)
    tgt = tl.load(target_ptr + d_off)
    w0 = tl.load(weight_ptr + d_off)
    s = tl.sum(tgt * tgt) + tl.sum(w0 * w0) - 2.0 * tl.sum(tgt * w0)
    tl.store(out_ptr + 1, s)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)

    def forward(self, x, target):
        w = self.embedding.weight
        out = torch.empty(2, device=x.device, dtype=torch.float32)
        _fullrow_sum_kernel[(1,)](w, x, target, out, BLOCK_DIM=16)
        _finalize_kernel[(1,)](out, target, w, x, BLOCK_DIM=16)
        return out
