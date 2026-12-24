import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sigmoid_kernel(index_ptr, weight_ptr, out_ptr,
                              num_rows, E, D,
                              BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(index_ptr + pid)
    base = idx * D
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    vals = tl.load(weight_ptr + base + offs, mask=mask)
    sig = tl.sigmoid(vals)
    out_offs = pid * D + offs
    tl.store(out_ptr + out_offs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_shape = input_shape

    def forward(self, x):
        index = x
        weight = self.embedding.weight
        E = weight.shape[0]
        D = weight.shape[1]
        out_shape = tuple(index.shape) + (D,)
        out = torch.empty(out_shape, device=weight.device, dtype=weight.dtype)
        num_rows = index.numel()
        index_flat = index.reshape(-1)
        out_flat = out.reshape(-1, D)

        BLOCK_SIZE = triton.next_power_of_2(D)
        grid = (num_rows,)
        _embedding_sigmoid_kernel[grid](
            index_flat, weight, out_flat,
            num_rows, E, D,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


# Preserve reference entry-point names for the evaluator to inspect.
batch_size = 32
num_embeddings = 500
embedding_dim = 128
input_shape = (batch_size, 10)


def get_inputs():
    return [torch.randint(0, num_embeddings, input_shape)]


def get_init_inputs():
    return [num_embeddings, embedding_dim, input_shape]
