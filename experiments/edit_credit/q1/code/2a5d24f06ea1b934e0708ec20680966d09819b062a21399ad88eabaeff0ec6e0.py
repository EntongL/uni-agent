import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_all_kernel(
    IDX, W, OUT,
    num_emb, emb_dim,
    NE,  # int32 runtime row tile count (== batch_size here)
    E: tl.constexpr,   # embedding_dim (small power-of-two constexpr)
    NEC: tl.constexpr, # next_pow2(num_embeddings) (small power-of-two constexpr)
):
    pid = tl.program_id(0)
    offs = pid + tl.arange(0, E)
    mask = offs < NE
    # gather one weight row per batch element: row_ptr = idx * E + [0..E)
    idx = tl.load(IDX + offs, mask=mask, other=0).to(tl.int64)
    base = idx * E + tl.arange(0, E)
    # load the (B, E) gathered values as 2D [1, E]; rows beyond batch stay False
    v = tl.load(W + base[:, None], mask=mask[:, None], other=0.0)
    nz = tl.sum(tl.where(v != 0.0, 1, 0), axis=1)  # [E], E rows, E real -> row0 valid
    res = (nz == E) & mask
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        x = x.reshape(-1).contiguous()
        dev = x.device
        batch = x.shape[0]
        emb_dim = self.embedding_dim
        num_emb = self.num_embeddings
        w = self.weight.reshape(num_emb, emb_dim)

        E = max(1, triton.next_power_of_2(emb_dim))
        NEC = max(1, triton.next_power_of_2(num_emb))
        out = torch.empty((batch,), device=dev, dtype=torch.bool)

        grid = (triton.cdiv(batch, E),)
        _emb_all_kernel[grid](
            x, w, out,
            num_emb, emb_dim, batch,
            E=E, NEC=NEC,
            num_warps=1,
        )
        return out
