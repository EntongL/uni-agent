import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_tile_kernel(W_ptr, X_ptr, Out_ptr,
                            B, S, E,
                            BLOCK_S: tl.constexpr, BLOCK_E: tl.constexpr):
    # Fixed 256-program grid; each program loops tiles of the flattened (B*S) rows.
    num_prog = tl.num_programs(0)
    base = tl.program_id(0) * B * S
    r = base
    while r < B * S:
        r0 = tl.minimum(r, B * S - 1)
        offs_s = tl.arange(0, BLOCK_S)
        offs_e = tl.arange(0, BLOCK_E)
        rows = r0 + offs_s
        m = rows < B * S
        rb = rows // S
        rs = rows % S
        idx = tl.load(X_ptr + rb * S + rs, mask=m, other=0)
        wrow = idx * E
        vals = tl.load(W_ptr + wrow[:, None] + offs_e[None, :], mask=m[:, None])
        vals = tl.exp(2.0 * vals)
        vals = (vals - 1.0) / (vals + 1.0)
        tl.store(Out_ptr + rows[:, None] * E + offs_e[None, :], vals, mask=m[:, None])
        r += num_prog


class ModelNew(nn.Module):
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
        N = B * S
        BLOCK_S = triton.next_power_of_2(max(1, S))
        BLOCK_E = triton.next_power_of_2(max(1, E))
        grid = 256
        _embed_tanh_tile_kernel[(grid,)](
            W, x, out, B, S, E,
            BLOCK_S=BLOCK_S, BLOCK_E=BLOCK_E,
        )
        return out
