import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(idx_ptr, weight_ptr, out_ptr, E, N,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < (N * E)
    m = offs // E
    e = offs - m * E
    idx = tl.load(idx_ptr + m * N + e, mask=mask, other=0)
    val = tl.load(weight_ptr + idx * E + e, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.sigmoid(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        weight = self.embedding.weight
        M, N = x.shape
        E = weight.shape[1]
        out = torch.empty((M * E,), device=x.device, dtype=weight.dtype)

        BLOCK = 256
        numel = M * E
        grid = (triton.cdiv(numel, BLOCK),)
        _emb_sigmoid_kernel[grid](x, weight, out, E, N, BLOCK)
        return out
