import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_embedding_kernel(
    x_ptr, weight_ptr, out_ptr,
    num_rows, embed_dim,
    BLOCK_EMBED: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x_ptr + row)
    idx = tl.abs(idx)
    cols = tl.arange(0, BLOCK_EMBED)
    mask = cols < embed_dim
    vals = tl.load(weight_ptr + idx * embed_dim + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * embed_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(
        self, embed_dim, num_embeddings, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse, vocab_size
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(
            num_embeddings,
            embed_dim,
            padding_idx=padding_idx,
            max_norm=max_norm,
            norm_type=norm_type,
            scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
        )

    def forward(self, x):
        x = torch.abs(x)
        shape = x.shape
        flat = x.reshape(-1)
        num_rows = flat.shape[0]
        weight = self.embedding.weight
        out = torch.empty((num_rows, self.embed_dim), dtype=weight.dtype, device=weight.device)
        BLOCK_EMBED = triton.next_power_of_2(self.embed_dim)
        _abs_embedding_kernel[(num_rows,)](
            flat, weight, out,
            num_rows, self.embed_dim,
            BLOCK_EMBED=BLOCK_EMBED,
        )
        return out.reshape(shape + (self.embed_dim,))
