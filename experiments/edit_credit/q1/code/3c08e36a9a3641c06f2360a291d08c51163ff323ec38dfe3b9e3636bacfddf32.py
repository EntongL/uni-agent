import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(x, out,
                              batch_size, input_size,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x + row * input_size
    base2 = base + batch_size * input_size

    dot = tl.zeros((), dtype=x.dtype.element_ty)
    norm1_sq = tl.zeros((), dtype=x.dtype.element_ty)
    norm2_sq = tl.zeros((), dtype=x.dtype.element_ty)

    for start in tl.range(0, input_size, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < input_size
        a = tl.load(base + offsets, mask=mask)
        b = tl.load(base2 + offsets, mask=mask)
        dot += tl.sum(a * b)
        norm1_sq += tl.sum(a * a)
        norm2_sq += tl.sum(b * b)

    similarity = dot / (tl.sqrt(norm1_sq) * tl.sqrt(norm2_sq))
    tl.store(out + row, similarity)


class ModelNew(nn.Module):
    def __init__(self, input_size, batch_size):
        super().__init__()
        self.input_size = input_size
        self.batch_size = batch_size

    def forward(self, x):
        out = torch.empty(self.batch_size, device=x.device, dtype=x.dtype)
        _cosine_similarity_kernel[(self.batch_size,)](
            x, out,
            self.batch_size, self.input_size,
            BLOCK_SIZE=32,
        )
        return out
