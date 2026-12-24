import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(
    emb_ptr,        # [N, D] float32 embedding table
    idx_ptr,        # [B, L] int32 input tensor (native strides)
    out_ptr,        # [B, L, D] float32 output (contiguous)
    L,
    D,
    Lstride,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    l = tl.program_id(1)
    idx = tl.load(idx_ptr + b * Lstride + l).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    vals = tl.load(emb_ptr + idx * D + offs_d)
    t = tl.math.tanh(vals)
    base = (b * L + l).to(tl.int64) * D
    tl.store(out_ptr + base + offs_d, t)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        D = weight.shape[1]
        B = x.shape[0]
        L = x.shape[1]
        xint = x.to(torch.int32).contiguous()
        out = torch.empty((B, L, D), dtype=weight.dtype, device=x.device)

        BLOCK_D = triton.next_power_of_2(D)
        grid = (B, L)
        _embedding_tanh_kernel[grid](weight, xint, out, L, D, xint.stride(0), BLOCK_D=BLOCK_D)
        return out
