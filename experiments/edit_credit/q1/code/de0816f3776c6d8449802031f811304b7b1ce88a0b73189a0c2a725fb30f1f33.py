import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(P_ptr, weight_ptr, out_ptr, E,
                        BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    p = tl.load(P_ptr + offs)
    val = tl.load(weight_ptr + p * E + offs)
    tl.store(out_ptr + offs, tl.sigmoid(val))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        weight = self.embedding.weight
        M, N = x.shape
        E = weight.shape[1]
        NUM = M * E
        row = torch.arange(M * N, device=x.device, dtype=x.dtype)
        P = (x.reshape(-1) * E + row.repeat_interleave(E)).reshape(-1)
        out = torch.empty((NUM,), device=x.device, dtype=weight.dtype)

        BLOCK = 256
        grid = (triton.cdiv(NUM, BLOCK),)
        _emb_sigmoid_kernel[grid](P, weight, out, E, BLOCK)
        return out
