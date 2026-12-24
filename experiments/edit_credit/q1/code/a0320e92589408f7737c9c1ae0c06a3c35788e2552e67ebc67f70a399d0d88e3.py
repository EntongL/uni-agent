import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    embed_ptr,    # *fp32  [num_embeddings, D]
    idx_ptr,      # *i64   [B]
    param_ptr,    # *fp32  [N, D] contiguous
    out_ptr,      # *fp32  [B, D]
    D,
    N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    dmask = offs_d < D

    idx = tl.load(idx_ptr + row)
    acc = tl.load(embed_ptr + idx * D + offs_d, mask=dmask, other=0.0)

    for k in tl.static_range(N):
        pvec = tl.load(param_ptr + k * D + offs_d, mask=dmask, other=0.0)
        acc += pvec

    tl.store(out_ptr + row * D + offs_d, acc, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.param_dict = nn.ParameterDict(param_dict)
        self.D = embedding_dim
        self.names = list(param_dict.keys())

    def forward(self, x):
        x = x.contiguous()
        embed = self.embedding.weight  # [num_embeddings, D]
        D = self.D
        B = x.shape[0]
        params = torch.stack([self.param_dict[n] for n in self.names])  # [N, D]
        N = params.shape[0]
        out = torch.empty((B, D), dtype=embed.dtype, device=embed.device)
        grid = (B,)
        _embedding_add_kernel[grid](
            embed, x, params, out, D, N,
            BLOCK_D=triton.next_power_of_2(D),
        )
        return out
