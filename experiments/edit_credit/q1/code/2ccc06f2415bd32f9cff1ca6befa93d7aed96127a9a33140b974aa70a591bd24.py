import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_kernel(weight_ptr, idx_ptr, out_ptr,
                       N, D,
                       BLK_IDX: tl.constexpr, BLK_D: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)

    idx_off = pid_n * BLK_IDX + tl.arange(0, BLK_IDX)
    d_off = pid_d * BLK_D + tl.arange(0, BLK_D)

    n_mask = idx_off < N
    d_mask = d_off < D

    idx = tl.load(idx_ptr + idx_off, mask=n_mask, other=0)

    # load weight rows for each index: shape [BLK_IDX, BLK_D]
    w_ptrs = weight_ptr + idx[:, None] * D + d_off[None, :]
    mask2d = n_mask[:, None] & d_mask[None, :]
    w = tl.load(w_ptrs, mask=mask2d, other=0.0)

    y = tl.math.tanh(w)

    out_ptrs = out_ptr + idx_off[:, None] * D + d_off[None, :]
    tl.store(out_ptrs, y, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_length = input_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        dev = x.device
        B, L = x.shape
        N = B * L
        D = self.embedding_dim

        idx = x.reshape(-1).contiguous()
        out = torch.empty((N, D), dtype=weight.dtype, device=dev)

        BLK_IDX = 32
        BLK_D = 64
        grid = (triton.cdiv(N, BLK_IDX), triton.cdiv(D, BLK_D))
        _embed_tanh_kernel[grid](weight, idx, out, N, D,
                                 BLK_IDX=BLK_IDX, BLK_D=BLK_D)
        return out.reshape(B, L, D)


num_embeddings = 1000
embedding_dim = 256
batch_size = 128
input_length = 5


def get_inputs():
    x = torch.randint(0, num_embeddings, (batch_size, input_length))
    return [x]


def get_init_inputs():
    return [num_embeddings, embedding_dim, input_length]
