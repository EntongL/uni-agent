import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(x, out, batch_size, input_size):
    row = tl.program_id(0)
    # pointers to x1[row] and x2[row]
    x1_ptr = x + row * input_size
    x2_ptr = x + (batch_size + row) * input_size

    dot_acc = tl.zeros((), dtype=x.dtype)
    norm1_acc = tl.zeros((), dtype=x.dtype)
    norm2_acc = tl.zeros((), dtype=x.dtype)

    offs = tl.arange(0, input_size)
    x1 = tl.load(x1_ptr + offs)
    x2 = tl.load(x2_ptr + offs)

    dot_acc += tl.sum(x1 * x2)
    norm1_acc += tl.sum(x1 * x1)
    norm2_acc += tl.sum(x2 * x2)

    denom = tl.sqrt(norm1_acc) * tl.sqrt(norm2_acc)
    sim = dot_acc / denom
    tl.store(out + row, sim)


class ModelNew(nn.Module):
    def __init__(self, input_size, batch_size):
        super().__init__()
        self.input_size = input_size
        self.batch_size = batch_size

    def forward(self, x):
        out = torch.empty(self.batch_size, device=x.device, dtype=x.dtype)
        _cosine_similarity_kernel[(self.batch_size,)](x, out, self.batch_size, self.input_size)
        return out
