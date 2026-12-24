import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_rsqrt_sum_kernel(
    idx_ptr,
    weight_ptr,
    out_ptr,
    batch_size,
    seq_len,
    EMBEDDING_DIM: tl.constexpr,
    eps,
):
    row = tl.program_id(0)
    if row >= batch_size * seq_len:
        return
    token = tl.load(idx_ptr + row)
    dim = tl.arange(0, EMBEDDING_DIM)
    vec = tl.load(weight_ptr + token * EMBEDDING_DIM + dim)
    ss = tl.sum(vec * vec)
    out = vec * tl.rsqrt(ss + eps)
    tl.store(out_ptr + row * EMBEDDING_DIM + dim, out)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer(
            "weight", torch.randn(num_embeddings, embedding_dim) * 0.02
        )

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], x.shape[1], self.embedding_dim),
            device=x.device,
            dtype=self.weight.dtype,
        )
        batch_size, seq_len = x.shape
        _embed_rsqrt_sum_kernel[(batch_size * seq_len,)](
            x,
            self.weight,
            out,
            batch_size,
            seq_len,
            self.embedding_dim,
            1e-9,
        )
        return out
