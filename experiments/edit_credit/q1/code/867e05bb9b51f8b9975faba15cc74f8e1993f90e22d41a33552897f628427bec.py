import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_relu_kernel(embedding_weight, indices, output,
                           embedding_dim,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices + row)
    block_start = tl.program_id(1) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < embedding_dim
    values = tl.load(embedding_weight + idx * embedding_dim + offsets, mask=mask)
    values = tl.maximum(values, 0)
    tl.store(output + row * embedding_dim + offsets, values, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, bias):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings,
            embedding_dim,
            padding_idx=None,
            max_norm=None,
            norm_type=2,
            scale_grad_by_freq=False,
            sparse=False,
            _weight=None,
        )
        self.relu = nn.ReLU(inplace=False)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        output = torch.empty((x.shape[0], self.embedding_dim),
                             device=x.device,
                             dtype=self.embedding.weight.dtype)
        BLOCK_SIZE = 64
        grid = (x.shape[0], triton.cdiv(self.embedding_dim, BLOCK_SIZE))
        _embedding_relu_kernel[grid](self.embedding.weight, x, output,
                                     self.embedding_dim,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return output
