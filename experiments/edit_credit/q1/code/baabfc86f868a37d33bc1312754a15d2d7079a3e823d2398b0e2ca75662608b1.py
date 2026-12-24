import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _embedding_kernel(idx_ptr, weight_ptr, out_ptr, emb_dim, n_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row < n_rows:
        idx = tl.load(idx_ptr + row)
        cols = tl.arange(0, BLOCK)
        mask = cols < emb_dim
        vals = tl.load(weight_ptr + idx * emb_dim + cols, mask=mask)
        tl.store(out_ptr + row * emb_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, exp_input_dim, emb_num_embeddings, emb_embedding_dim):
        super().__init__()
        self.emb_num_embeddings = emb_num_embeddings
        self.emb_embedding_dim = emb_embedding_dim
        self._weight = torch.randn(emb_num_embeddings, emb_embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        weight = self._weight.to(x.device)
        n_elements = x.numel()
        exp_out = torch.empty_like(x)
        _exp_kernel[(1,)](x, exp_out, n_elements, BLOCK=32)
        idx = exp_out.long()
        out = torch.empty((x.shape[0], self.emb_embedding_dim), dtype=x.dtype, device=x.device)
        _embedding_kernel[(x.shape[0],)](idx, weight, out, self.emb_embedding_dim, x.shape[0], BLOCK=32)
        return out
