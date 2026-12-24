import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_kernel(x_ptr, weight_ptr, out_ptr,
                       M, N, P,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # per-token mapping for this m-tile, uniform over the n axis
    m_tok = offs_m * P
    idx = tl.load(x_ptr + m_tok)  # [BLOCK_M] int64 token ids

    for s in range(0, P):
        offs_2d = offs_m[:, None] * P + s
        offs_3d = offs_2d[:, None] * N + offs_n[None, :]
        tok = tl.load(x_ptr + offs_2d)          # [BLOCK_M, 1]
        offs_w = tok * N + offs_n[None, :]      # [BLOCK_M, BLOCK_N]
        w = tl.load(weight_ptr + offs_w)
        y = tl.tanh(w)
        tl.store(out_ptr + offs_3d, y)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_length = input_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        dtype = weight.dtype
        dev = x.device
        B, L = x.shape
        M = B * L
        N = weight.shape[1]
        P = L

        x_int64 = x.to(torch.int64).contiguous()
        out = torch.empty((B, L, N), device=dev, dtype=dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        grid_m = (M + BLOCK_M - 1) // BLOCK_M
        grid_n = (N + BLOCK_N - 1) // BLOCK_N
        grid = (grid_m * grid_n,)

        _embed_tanh_kernel[(grid,)](
            x_int64, weight, out,
            M, N, P,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
