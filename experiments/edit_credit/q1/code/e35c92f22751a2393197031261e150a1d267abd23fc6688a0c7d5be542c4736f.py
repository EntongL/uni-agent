import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_kernel(w_ptr, idx_ptr, out_ptr,
                       L: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    li = tl.arange(0, L)
    dj = tl.arange(0, D)
    ids = tl.load(idx_ptr + pid * L + li)
    base = w_ptr + (ids * D)[:, None] + dj[None, :]
    val = tl.load(base)
    u = 2.0 * val
    e = tl.exp(u)
    tanh_val = (e - 1.0) / (e + 1.0)
    tl.store(out_ptr + pid * (L * D) + li[:, None] * D + dj[None, :], tanh_val)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.embedding.weight
        B, L = x.shape
        D = w.shape[1]
        out = torch.empty((B, L, D), device=x.device, dtype=w.dtype)
        _embed_tanh_kernel[(B,)](w, x, out, L=L, D=D)
        return out
