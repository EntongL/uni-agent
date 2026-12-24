import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    table, out, x,
    dim,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    token = tl.load(x + pid)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim
    row = tl.load(table + token * dim + offs_d, mask=mask_d, other=0.0)
    tl.store(out + pid * dim + offs_d, row, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        table = self.embedding.weight
        seq_len = x.shape[0]
        dim = table.shape[1]
        out = torch.empty((seq_len, dim), dtype=table.dtype, device=table.device)
        BLOCK_D = triton.next_power_of_2(dim)
        _embedding_gather_kernel[(seq_len,)](
            table, out, x,
            dim,
            BLOCK_D=BLOCK_D,
        )
        return out
