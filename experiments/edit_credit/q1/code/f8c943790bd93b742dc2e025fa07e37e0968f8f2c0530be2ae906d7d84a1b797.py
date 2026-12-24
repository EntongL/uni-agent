import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_kernel(idx_ptr, w_ptr, out_ptr,
                       B, L, D,
                       BM: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)

    idx_m = offs_m % L
    b = offs_m // L
    r = b * L + idx_m

    idx = tl.load(idx_ptr + r)

    ptrs = w_ptr + idx[:, None] * D + offs_k[None, :]
    w = tl.load(ptrs)
    y = tl.math.tanh(w)

    optr = out_ptr + offs_m[:, None] * D + offs_k[None, :]
    tl.store(optr, y)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        w = self.embedding.weight
        B = x.shape[0]
        L = x.shape[1]
        D = w.shape[1]

        out = torch.empty((B, L, D), device=x.device, dtype=w.dtype)

        BM = 16
        BK = 128
        grid = (B * L // BM, D // BK)
        _embed_tanh_kernel[grid](x, w, out, B, L, D, BM=BM, BK=BK)
        return out
