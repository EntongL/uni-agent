import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sigmoid_kernel(IDX, WEIGHT, OUT,
                              num_cols,
                              BLK: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(IDX + row)
    offs = tl.arange(0, BLK)
    mask = offs < num_cols
    base = idx * num_cols
    ptrs = WEIGHT + base + offs
    vals = tl.load(ptrs, mask=mask)
    sig = tl.sigmoid(vals)
    out_ptrs = OUT + row * num_cols + offs
    tl.store(out_ptrs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_shape = input_shape
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight)

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight
        out = torch.empty(x.shape + (self.embedding_dim,), dtype=weight.dtype, device=x.device)
        flat_idx = x.reshape(-1)
        out_flat = out.reshape(-1)
        num_rows = flat_idx.numel()
        num_cols = self.embedding_dim
        BLK = triton.next_power_of_2(num_cols)
        grid = (num_rows,)
        _embedding_sigmoid_kernel[grid](flat_idx, weight, out_flat, num_cols, BLK=BLK)
        return out
