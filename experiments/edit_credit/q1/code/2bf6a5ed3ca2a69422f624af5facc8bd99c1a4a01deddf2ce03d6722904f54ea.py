import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(idx_ptr, weight_ptr, out_ptr, num_embeddings,
                      embedding_dim, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < embedding_dim
    base = idx * embedding_dim
    vals = tl.load(weight_ptr + base + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, max_norm,
                 norm_type, scale_grad_by_freq, sparse):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(num_embeddings, embedding_dim, dtype=torch.float32)
        )
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.weight
        emb_dim = weight.shape[1]
        shape = x.shape
        flat = x.reshape(-1)
        n = flat.numel()
        out = torch.empty(
            (n, emb_dim), dtype=weight.dtype, device=weight.device
        )
        BLOCK_D = triton.next_power_of_2(emb_dim)
        grid = (n,)
        _embedding_kernel[grid](
            flat, weight, out,
            self.num_embeddings, emb_dim,
            BLOCK_D=BLOCK_D,
        )
        return out.reshape(shape + (emb_dim,))
