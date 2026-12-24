import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_tanh_kernel(
    idx_ptr,
    weight_ptr,
    out_ptr,
    input_length: tl.constexpr,
    embedding_dim,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < embedding_dim

    base_row = idx_ptr + pid * input_length
    for i in tl.static_range(input_length):
        idx = tl.load(base_row + i)
        offs = idx * embedding_dim + offs_n
        w = tl.load(weight_ptr + offs, mask=mask_n)
        r = tl.math.tanh(w)
        out_offs = pid * input_length * embedding_dim + i * embedding_dim + offs_n
        tl.store(out_ptr + out_offs, r, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        input_length = self.input_length
        out = torch.empty(
            (batch_size, input_length, embedding_dim),
            dtype=self.embedding.weight.dtype,
            device=x.device,
        )
        BLOCK_N = triton.next_power_of_2(embedding_dim)
        _emb_tanh_kernel[(batch_size,)](
            x,
            self.embedding.weight,
            out,
            input_length,
            embedding_dim,
            BLOCK_N=BLOCK_N,
        )
        return out
