import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_tanh_kernel(idx_ptr, emb_ptr, out_ptr, M, L, E,
                     BLK_I: tl.constexpr, BLK_D: tl.constexpr):
    pid = tl.program_id(0)
    N = tl.num_programs(0)
    d_off = tl.arange(0, BLK_D)
    e_mask = d_off < E
    for m in range(pid, M, N):
        i = m // L
        c = m - i * L
        b = tl.load(idx_ptr + i * L + c)
        emb = tl.load(emb_ptr + b * E + d_off, mask=e_mask, other=0.0)
        v = tl.math.tanh(emb)
        tl.store(out_ptr + m * E + d_off, v, mask=e_mask)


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
        M = idx.numel()
        out = torch.empty((M, E), dtype=emb.dtype, device=emb.device)
        N = 256
        _emb_tanh_kernel[(N,)](idx, emb, out, M, L, E,
                               BLK_I=32, BLK_D=triton.next_power_of_2(E))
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
