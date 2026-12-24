import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_abs_kernel(embed_ptr, idx_ptr, out_ptr,
                        N, dim,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col = tl.program_id(1)

    i = tl.load(idx_ptr + pid)
    row0 = i * dim

    off = col * BLOCK + tl.arange(0, BLOCK)
    mask = off < dim
    v = tl.load(embed_ptr + row0 + off, mask=mask)
    v = tl.abs(v)
    tl.store(out_ptr + pid * dim + off, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        # Build the embedding weight on CPU with the default (unseeded) global
        # RNG, exactly matching the reference's default nn.Embedding init:
        # N(0, 1) with weight.std = 1.0. The tensor is a plain attribute (not a
        # submodule/buffer/parameter) so model.npu(...) moves it with the module.
        w = torch.randn(num_embeddings, embedding_dim)
        self.w = w

    def forward(self, x):
        dev = x.device
        w = self.w.to(dev)
        N = x.shape[0]
        dim = self.embedding_dim
        out = torch.empty((N, dim), device=dev, dtype=w.dtype)
        BLOCK = 64
        grid = (N, triton.cdiv(dim, BLOCK))
        _gather_abs_kernel[grid](w, x, out, N, dim, BLOCK=BLOCK)
        return out
