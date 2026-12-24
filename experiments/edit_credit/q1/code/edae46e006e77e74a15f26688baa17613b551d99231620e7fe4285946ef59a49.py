import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(emb, idx, addv, out,
                    seq_len, E,
                    BLOCK_E: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    d0 = tl.program_id(1)
    j = tl.arange(0, BLOCK_E)
    k = tl.arange(0, BLOCK_D)
    mask_e = j < E
    eidx = tl.load(idx + row * seq_len + j, mask=mask_e, other=0)
    embp = emb + eidx[:, None] * E + d0 * BLOCK_D + k[None, :]
    e = tl.load(embp, mask=mask_e[:, None], other=0.0)
    a = tl.load(addv + d0 * BLOCK_D + k)
    outp = out + row * seq_len * E + j[:, None] * E + d0 * BLOCK_D + k[None, :]
    tl.store(outp, e + a[None, :], mask=mask_e[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        E = x.shape[2]
        device = x.device
        out = torch.empty((batch_size, seq_len, E), dtype=x.dtype, device=device)
        BLOCK_D = 64
        if E % BLOCK_D == 0:
            BLOCK_E = triton.next_power_of_2(seq_len)
            d_blocks = E // BLOCK_D
        else:
            BLOCK_E = 1
            d_blocks = triton.cdiv(E, BLOCK_D)
        _emb_add_kernel[(batch_size, d_blocks)](
            self.embedding.weight, indices, self.add_value, out,
            seq_len, E,
            BLOCK_E=BLOCK_E, BLOCK_D=BLOCK_D,
        )
        return out
