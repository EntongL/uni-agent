import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_kernel(weight_ptr, idx_ptr, out_ptr, max_norm,
                       R, NUM_DIM,
                       BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    m = offs < R
    idx = tl.load(idx_ptr + offs, mask=m, other=0)
    d = tl.arange(0, BLOCK_D)
    dm = d < NUM_DIM
    wp = weight_ptr + idx[:, None] * NUM_DIM + d[None, :]
    w = tl.load(wp, mask=(m[:, None] & dm[None, :]), other=0.0)
    w = tl.minimum(w, max_norm)
    op = out_ptr + offs[:, None] * NUM_DIM + d[None, :]
    tl.store(op, w, mask=(m[:, None] & dm[None, :]))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = float(max_norm)
        self.register_buffer('weight', torch.randn((num_embeddings, embedding_dim)))

    def forward(self, x):
        NUM_DIM = self.embedding_dim
        R = x.numel()
        out = self.weight.new_empty((R, NUM_DIM))
        BLOCK_D = triton.next_power_of_2(max(1, NUM_DIM))
        BLOCK_R = triton.next_power_of_2(max(1, R))
        _embed_clip_kernel[(triton.cdiv(R, BLOCK_R),)](
            self.weight, x, out, self.max_norm,
            R, NUM_DIM,
            BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D,
        )
        return out


def get_inputs():
    return [torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)]


def get_init_inputs():
    return [10, 5, 2.0]
