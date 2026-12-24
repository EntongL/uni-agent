import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_kernel(x_ptr, w_ptr, out_ptr, M, D, max_norm,
                       BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(x_ptr + pid)
    idx64 = idx.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    dmask = offs_d < D
    woffs = idx64 * D + offs_d
    val = tl.load(w_ptr + woffs, mask=dmask, other=0.0)
    val = tl.minimum(val, max_norm)
    ooffs = pid.to(tl.int64) * D + offs_d
    tl.store(out_ptr + ooffs, val, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        D = self.embedding_dim
        x1d = x.reshape(-1)
        w = self.embedding.weight
        out = torch.empty((M, D), dtype=w.dtype, device=x.device)
        if M == 0 or D == 0:
            return out
        BLOCK_D = triton.next_power_of_2(max(D, 1))
        _embed_clip_kernel[(M,)](
            x1d, w, out, M, D, float(self.max_norm), BLOCK_D
        )
        return out


def get_inputs():
    return [torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)]


def get_init_inputs():
    return [10, 5, 2.0]
