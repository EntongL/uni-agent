import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    table, out, x,
    seq_len, dim,
    is_stack,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one token index across the batch of sequences.
    # x is a 1D tensor of token ids of length seq_len.
    token = x[pid]
    # Load the embedding row for this token.
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim
    row = tl.load(table + token * dim + offs_d, mask=mask_d, other=0.0)
    # Output layout:
    #   stack: out has shape [num_seqs, seq_len, dim]; each xi is a scalar index
    #          producing a [seq_len, dim] slice. x has seq_len entries, so the
    #          result is [seq_len, seq_len, dim]? No: each xi is a scalar, so
    #          embedding(xi) has shape [dim]. There are seq_len of them.
    #          stack -> [seq_len, dim]; cat -> [seq_len, dim].
    # Actually x = [1,2,4,5,3] (5 scalars). embedding(xi) for scalar xi -> shape [dim].
    # So embeddings is a list of 5 tensors each [dim].
    #   stack(dim=0) -> [5, dim]
    #   cat(dim=0)   -> [5, dim]
    # Both produce the same [seq_len, dim] layout here.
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
            seq_len, dim,
            self.inputs == "stack",
            BLOCK_D=BLOCK_D,
        )
        return out
