import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_sig_kernel(idx_ptr, w_ptr, out_ptr,
                    B, L, D,
                    BL: tl.constexpr,
                    BR: tl.constexpr):
    pid = tl.program_id(0)
    offs_c = tl.arange(0, BR)
    offs_k = tl.arange(0, BL)
    idx = tl.load(idx_ptr + pid * L + offs_k)
    w = tl.load(w_ptr + idx[:, None] * D + offs_c[None, :])
    sig = tl.sigmoid(w)
    tl.store(out_ptr + pid * L * D + offs_k[:, None] * D + offs_c[None, :], sig)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_shape = input_shape
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        w = self.embedding.weight
        B, L = x.shape
        D = w.shape[1]
        out = torch.empty((B, L, D), device=w.device, dtype=w.dtype)
        BL = triton.next_power_of_2(L)
        BR = triton.next_power_of_2(D)
        _emb_sig_kernel[(B,)](x, w, out, L, D, BL=BL, BR=BR)
        return out
