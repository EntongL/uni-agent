import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    num_indices,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(indices_ptr + pid)

    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim

    src = weight_ptr + idx * embedding_dim + offs
    vals = tl.load(src, mask=mask)
    vals = tl.abs(vals)
    tl.store(out_ptr + pid * embedding_dim + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )
        nn.init.normal_(self.weight, mean=0.0, std=1.0)

    def forward(self, x):
        x = x.reshape(-1)
        num_indices = x.numel()
        embedding_dim = self.embedding_dim
        out = torch.empty(
            (num_indices, embedding_dim),
            dtype=self.weight.dtype,
            device=x.device,
        )
        if num_indices > 0:
            BLOCK_DIM = triton.next_power_of_2(embedding_dim)
            _embedding_abs_kernel[(num_indices,)](
                self.weight,
                x,
                out,
                embedding_dim,
                num_indices,
                BLOCK_DIM=BLOCK_DIM,
            )
        return out
