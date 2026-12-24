import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    embed_ptr,    # *fp32  [num_embeddings, D]
    idx_ptr,      # *i64   [B]
    p0, p1, p2, p3, p4, p5, p6, p7,  # *fp32 [D] each param (or null)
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

    for k in tl.static_range(8):
        if k < N:
            if k == 0:
                sel = p0
            elif k == 1:
                sel = p1
            elif k == 2:
                sel = p2
            elif k == 3:
                sel = p3
            elif k == 4:
                sel = p4
            elif k == 5:
                sel = p5
            elif k == 6:
                sel = p6
            else:
                sel = p7
            pvec = tl.load(sel + offs_d, mask=dmask, other=0.0)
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
        tensors = [self.param_dict[n] for n in self.names]
        N = len(tensors)
        out = torch.empty((B, D), dtype=embed.dtype, device=embed.device)
        grid = (B,)
        _embedding_add_kernel[grid](
            embed, x,
            tensors[0] if N > 0 else x,
            tensors[1] if N > 1 else x,
            tensors[2] if N > 2 else x,
            tensors[3] if N > 3 else x,
            tensors[4] if N > 4 else x,
            tensors[5] if N > 5 else x,
            tensors[6] if N > 6 else x,
            tensors[7] if N > 7 else x,
            out, D, N,
            BLOCK_D=triton.next_power_of_2(D),
        )
        return out
