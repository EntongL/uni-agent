import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_elementwise_kernel(x_ptr, out_ptr, n_elements,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    vals = tl.load(x_ptr + offsets, mask=mask)
    result = tl.math.tanh(vals)
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        # Do embedding lookup via PyTorch (gather/index operation)
        emb_out = self.embedding(x)
        # Apply tanh via Triton kernel
        emb_flat = emb_out.reshape(-1)
        n_elements = emb_flat.numel()
        out_flat = torch.empty_like(emb_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_elementwise_kernel[grid](
            emb_flat, out_flat, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out_flat.reshape(emb_out.shape)
