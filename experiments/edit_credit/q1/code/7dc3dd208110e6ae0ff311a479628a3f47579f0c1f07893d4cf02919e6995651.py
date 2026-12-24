import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(x_ptr, w_ptr, o_ptr, E, N,
                        NUM, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    idx = offs.to(tl.int32)
    m = idx // E
    n = idx - m * E
    e = tl.load(x_ptr + m * N + n)
    val = tl.load(w_ptr + e * E + n)
    tl.store(o_ptr + offs, tl.sigmoid(val))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        w = self.embedding.weight
        M, N = x.shape
        E = w.shape[1]
        NUM = M * E
        out = torch.empty((NUM,), device=x.device, dtype=w.dtype)
        BLOCK = 256
        grid = (triton.cdiv(NUM, BLOCK),)
        _emb_sigmoid_kernel[grid](x, w, out, E, N, NUM, BLOCK)
        return out
