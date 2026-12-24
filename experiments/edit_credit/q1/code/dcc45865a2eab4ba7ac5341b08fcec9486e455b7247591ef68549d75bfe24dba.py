import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_tanh(x_ptr, w_ptr, out_ptr, L, N, BM: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BM + tl.arange(0, BM)
    row = offs // L
    p = offs - row * L
    xoff = row * L + p
    idx = tl.load(x_ptr + xoff)
    woff = idx.to(w_ptr.dtype.element_ty) * N + tl.arange(0, N)[None, :]
    w = tl.load(w_ptr + woff)
    e = tl.exp(w * 2.0)
    y = (e - 1.0) / (e + 1.0)
    tl.store(out_ptr + offs[:, None] * N + tl.arange(0, N)[None, :], y)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_length = input_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.embedding.weight.contiguous()
        B, L = x.shape
        N = w.shape[1]
        M = B * L
        BM = 8
        x_i = x.to(torch.int64).contiguous()
        out = torch.empty((B, L, N), device=x.device, dtype=w.dtype)
        _embed_tanh[(M // BM,)](x_i, w, out, L, N, BM=BM)
        return out
