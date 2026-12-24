import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_pad_kernel(
    emb_ptr,
    idx_ptr,
    out_ptr,
    L,
    D,
    pad_left,
    pad_right,
    pad_value,
    BLOCK_D: tl.constexpr,
):
    # One program per output row of the (padded) last dimension.
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    dmask = d < D

    if (row >= pad_left) and (row < pad_left + L):
        tok = tl.load(idx_ptr + (row - pad_left))
        vals = tl.load(emb_ptr + tok * D + d, mask=dmask, other=0.0)
    else:
        vals = tl.full((BLOCK_D,), pad_value, dtype=emb_ptr.dtype.element_ty)

    out_row = out_ptr + row * (D + pad_left + pad_right)
    tl.store(out_row + d, vals, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_size, padding_value):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_size = padding_size
        self.padding_value = padding_value
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding.weight
        D = self.embedding_dim
        pad_left = self.padding_size[0]
        pad_right = self.padding_size[1]
        L = x.shape[0]
        out = torch.empty((L + pad_left + pad_right, D), device=x.device, dtype=emb.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        _embed_pad_kernel[(L + pad_left + pad_right,)](
            emb, x, out, L, D, pad_left, pad_right, self.padding_value,
            BLOCK_D=BLOCK_D,
        )
        return out
