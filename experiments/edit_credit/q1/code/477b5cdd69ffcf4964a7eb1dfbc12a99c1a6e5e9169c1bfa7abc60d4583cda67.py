import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(
    emb_ptr,        # [N, D] float32 embedding table
    idx_ptr,        # [L] int32 flattened index row
    out_ptr,        # [L, D] float32 output row
    D,
    BLOCK_D: tl.constexpr,
):
    idx = tl.load(idx_ptr)
    offs_d = tl.arange(0, BLOCK_D)
    row_ptr = emb_ptr + idx * D + offs_d
    vals = tl.load(row_ptr)
    t = tl.math.tanh(vals)
    out_row = out_ptr + tl.program_id(0).to(tl.int64) * D + offs_d
    tl.store(out_row, t)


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
        x64 = x.reshape(B * L).to(torch.int64).contiguous()
        idx32 = x64.to(torch.int32).contiguous()
        out = torch.empty((B, L, D), dtype=weight.dtype, device=x.device)

        BLOCK_D = triton.next_power_of_2(D)
        grid = (B * L,)
        _embedding_tanh_kernel[grid](weight, idx32, out, D, BLOCK_D=BLOCK_D)
        return out
