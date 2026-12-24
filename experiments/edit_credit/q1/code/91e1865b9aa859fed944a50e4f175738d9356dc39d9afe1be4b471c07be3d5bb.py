import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_tanh_kernel(idx_ptr, emb_ptr, out_ptr, input_length, E,
                     BLK_IDX: tl.constexpr, BLK_D: tl.constexpr):
    pid = tl.program_id(0)
    N = tl.num_programs(0)
    d_off = tl.arange(0, BLK_D)
    e_mask = d_off < E
    for i in range(pid, input_length, N):
        b = tl.load(idx_ptr + i * input_length + tl.arange(0, BLK_IDX))
        b = tl.where(tl.arange(0, BLK_IDX) < input_length, b, 0)
        emb = tl.load(emb_ptr + b[:, None] * E + d_off[None, :],
                      mask=(tl.arange(0, BLK_IDX) < input_length)[:, None] & e_mask[None, :],
                      other=0.0)
        v = tl.math.tanh(emb)
        tl.store(out_ptr + (i * input_length + tl.arange(0, BLK_IDX))[:, None] * E + d_off[None, :],
                 v,
                 mask=(tl.arange(0, BLK_IDX) < input_length)[:, None] & e_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_length = input_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        idx = x.to(torch.int64)
        emb = self.embedding.weight.contiguous()
        E = self.embedding_dim
        L = self.input_length
        M = idx.shape[0] * idx.shape[1]
        out = torch.empty((M, E), dtype=emb.dtype, device=emb.device)
        N = 256
        grid = (N,)
        _emb_tanh_kernel[grid](idx, emb, out, L, E,
                               BLK_IDX=32, BLK_D=triton.next_power_of_2(E))
        return out.view(idx.shape + (E,))


num_embeddings = 1000
embedding_dim = 256
batch_size = 128
input_length = 5


def get_inputs():
    x = torch.randint(0, num_embeddings, (batch_size, input_length))
    return [x]


def get_init_inputs():
    return [num_embeddings, embedding_dim, input_length]
