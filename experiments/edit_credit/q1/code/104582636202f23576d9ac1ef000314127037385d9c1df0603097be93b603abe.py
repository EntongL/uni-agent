import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(weight_ptr, indices_ptr, out_ptr,
                          embedding_dim, seq_len,
                          BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(indices_ptr + pid)
    d = tl.arange(0, BLOCK_D)
    mask = d < embedding_dim
    w = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask)
    w = tl.abs(w)
    tl.store(out_ptr + pid * embedding_dim + d, w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        out = torch.empty((x.shape[0], weight.shape[1]),
                          device=weight.device, dtype=weight.dtype)
        seq_len = x.shape[0]
        embedding_dim = weight.shape[1]
        BLOCK_D = triton.next_power_of_2(embedding_dim)
        _embedding_abs_kernel[(seq_len,)](
            weight, x, out,
            embedding_dim, seq_len,
            BLOCK_D=BLOCK_D,
        )
        return out
