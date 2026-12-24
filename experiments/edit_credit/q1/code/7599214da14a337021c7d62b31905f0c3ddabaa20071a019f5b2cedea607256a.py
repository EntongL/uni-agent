import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    num_embeddings,
    embedding_dim,
    num_rows,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row < num_rows:
        idx = tl.load(x_ptr + row).to(tl.int32)
        cols = tl.arange(0, BLOCK_DIM)
        mask = cols < embedding_dim
        vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
        tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight)

    def forward(self, x):
        x = x.reshape(-1)
        num_rows = x.numel()
        out = torch.empty(x.shape, device=self.weight.device, dtype=self.weight.dtype)
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        grid = (num_rows,)
        _embedding_kernel[grid](
            x,
            self.weight,
            out,
            self.num_embeddings,
            self.embedding_dim,
            num_rows,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
