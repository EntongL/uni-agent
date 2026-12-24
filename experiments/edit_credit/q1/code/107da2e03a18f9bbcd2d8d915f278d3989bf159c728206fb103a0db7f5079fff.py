import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_tanh_kernel(W, x, out, D, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = x.to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    w = tl.load(W + row * D + offs, mask=mask)
    res = tl.math.tanh(w)
    tl.store(out + pid * D + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        batch_size = x.shape[0]
        L = self.input_length
        D = self.embedding_dim
        M = batch_size * L
        out = torch.empty((batch_size, L, D), device=x.device, dtype=weight.dtype)
        x_flat = x.reshape(M).contiguous()
        BLOCK_SIZE = triton.next_power_of_2(D)
        _emb_tanh_kernel[(M,)](weight, x_flat, out, D, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
