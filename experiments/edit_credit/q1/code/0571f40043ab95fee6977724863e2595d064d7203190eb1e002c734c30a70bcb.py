import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(
    W, AV, IND, OUT,
    BS, E,
    BT: tl.constexpr, BE: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_e = tl.program_id(1)
    offs_t = pid_t * BT + tl.arange(0, BT)
    offs_e = pid_e * BE + tl.arange(0, BE)
    mask_t = offs_t < BS
    mask_e = offs_e < E
    mask = mask_t[:, None] & mask_e[None, :]
    idx = tl.load(IND + offs_t, mask=mask_t, other=0)
    w_offs = idx[:, None] * E + offs_e[None, :]
    val = tl.load(W + w_offs, mask=mask, other=0.0)
    add = tl.load(AV + offs_e, mask=mask_e, other=0.0)
    out_offs = offs_t[:, None] * E + offs_e[None, :]
    tl.store(OUT + out_offs, val + add[None, :], mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B, S = indices.shape
        BS = B * S
        E = self.add_value.shape[0]
        out = torch.empty((B, S, E), device=indices.device, dtype=self.add_value.dtype)
        BT = 16
        BE = triton.next_power_of_2(E)
        grid = ((BS + BT - 1) // BT, E // BE)
        _emb_add_kernel[grid](
            self.embedding.weight, self.add_value, indices, out,
            BS, E,
            BT=BT, BE=BE,
        )
        return out
