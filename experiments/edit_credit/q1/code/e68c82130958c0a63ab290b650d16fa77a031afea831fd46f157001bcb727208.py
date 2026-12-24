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
    # 2D grid: (batch, padded_row). Each program writes one output row of the
    # last (padded) dimension for one batch element.
    b = tl.program_id(0)
    r = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    dmask = d < D

    if (r >= pad_left) and (r < pad_left + L):
        tok = tl.load(idx_ptr + b * L + (r - pad_left))
        vals = tl.load(emb_ptr + tok * D + d, mask=dmask, other=0.0)
    else:
        vals = tl.full((BLOCK_D,), pad_value, dtype=emb_ptr.dtype.element_ty)

    out_row = out_ptr + b * (L + pad_left + pad_right) * D + r * D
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
        L = x.shape[-1]
        B = int(torch.prod(torch.tensor(x.shape[:-1], dtype=torch.int64)).item())
        P = L + pad_left + pad_right
        out = torch.empty(x.shape[:-1] + (P,), device=x.device, dtype=emb.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        _embed_pad_kernel[(B, P)](
            emb, x, out, L, D, pad_left, pad_right, self.padding_value,
            BLOCK_D=BLOCK_D,
        )
        return out
