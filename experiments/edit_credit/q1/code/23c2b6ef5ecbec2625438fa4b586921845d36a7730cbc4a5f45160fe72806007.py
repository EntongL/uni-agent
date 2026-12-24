import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_f32(x):
    e = tl.exp(x * 2.0)
    return (e - 1.0) / (e + 1.0)


@triton.jit
def _embed_tanh_kernel(x_ptr, weight_ptr, out_ptr,
                       N, P,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    idx = tl.load(x_ptr + pid_m * BLOCK_M + offs_m)  # [BLOCK_M] token ids

    for s in range(0, P):
        offs_2d = pid_m * BLOCK_M + offs_m
        offs_w = idx[:, None] * N + offs_n[None, :]
        w = tl.load(weight_ptr + offs_w)
        y = _tanh_f32(w.to(tl.float32)).to(out_ptr.dtype.element_ty)
        m_flat = offs_2d * P + s
        offs_out = m_flat[:, None] * N + offs_n[None, :]
        tl.store(out_ptr + offs_out, y)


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
        N = weight.shape[1]
        P = L

        x_int64 = x.to(torch.int64).contiguous()
        out = torch.empty((B, L, N), device=dev, dtype=dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        grid_m = (B * P + BLOCK_M - 1) // BLOCK_M
        grid_n = (N + BLOCK_N - 1) // BLOCK_N

        _embed_tanh_kernel[(grid_m, grid_n)](
            x_int64, weight, out,
            N, P,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
