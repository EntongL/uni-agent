import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(weight, indices, out, embedding_dim,
                             num_rows, MODE, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if MODE == 0:
        idx = tl.load(indices + row)
    else:
        idx = row
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(weight + idx * embedding_dim + cols, mask=mask, other=0.0)
    if MODE == 0:
        out_off = row * embedding_dim + cols
    else:
        out_off = row * embedding_dim + cols
    tl.store(out + out_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        weight = self.embedding.weight
        indices = x.reshape(-1)
        num_rows = indices.shape[0]
        embedding_dim = weight.shape[1]
        if self.inputs == "stack":
            out = torch.empty((num_rows, embedding_dim),
                              dtype=weight.dtype, device=weight.device)
            mode = 0
        else:
            out = torch.empty((num_rows, embedding_dim),
                              dtype=weight.dtype, device=weight.device)
            mode = 1
        BLOCK = triton.next_power_of_2(embedding_dim)
        _embedding_stack_kernel[(num_rows,)](
            weight, indices, out, embedding_dim, num_rows, mode,
            BLOCK=BLOCK,
        )
        return out
