import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_kernel(W_ptr, X_ptr, Out_ptr,
                       B, S, E,
                       BLOCK_S: tl.constexpr, BLOCK_E: tl.constexpr):
    # One program per batch row; each gathers its input_length embedding rows by
    # the token indices in x[b, :] and applies tanh.
    b = tl.program_id(0)
    offs_s = tl.arange(0, BLOCK_S)
    offs_e = tl.arange(0, BLOCK_E)
    row_start = b * S
    mask_s = offs_s < S
    idx = tl.load(X_ptr + row_start + offs_s, mask=mask_s, other=0)
    w_ptrs = W_ptr + idx[:, None] * E + offs_e[None, :]
    vals = tl.load(w_ptrs, mask=mask_s[:, None])
    e = tl.exp(2.0 * vals)
    vals = (e - 1.0) / (e + 1.0)
    out_ptrs = Out_ptr + (row_start + offs_s)[:, None] * E + offs_e[None, :]
    tl.store(out_ptrs, vals, mask=mask_s[:, None])


class Model(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        S = self.input_length
        E = self.embedding_dim
        dev = x.device
        W = self.embedding.weight
        out = torch.empty((B, S, E), device=dev, dtype=W.dtype)
        BLOCK_S = triton.next_power_of_2(max(1, S))
        BLOCK_E = triton.next_power_of_2(max(1, E))
        _embed_tanh_kernel[(B,)](
            W, x, out, B, S, E,
            BLOCK_S=BLOCK_S, BLOCK_E=BLOCK_E,
        )
        return out


class ModelNew(Model):
    pass
