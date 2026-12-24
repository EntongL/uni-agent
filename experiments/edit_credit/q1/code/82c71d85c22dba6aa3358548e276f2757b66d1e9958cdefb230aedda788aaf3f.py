import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_kernel(weight_ptr, idx_ptr, out_ptr, max_norm,
                       R, NUM_DIM,
                       BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    t = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    m = t < R
    idx = tl.load(idx_ptr + t, mask=m, other=0)
    c = tl.arange(0, BLOCK_D)
    cm = c < NUM_DIM
    val = tl.load(weight_ptr + idx * NUM_DIM + c[None, :],
                  mask=(m[:, None] & cm[None, :]), other=0.0)
    val = tl.minimum(val, max_norm)
    tl.store(out_ptr + t * NUM_DIM + c[None, :], val, mask=(m[:, None] & cm[None, :]))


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
        BLOCK_R = triton.next_power_of_2(max(1, min(R, 1024)))
        _embed_clip_kernel[(triton.cdiv(R, BLOCK_R),)](
            self.weight, x, out, self.max_norm,
            R, NUM_DIM,
            BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D,
        )
        return out.reshape(x.shape + (NUM_DIM,))


def get_inputs():
    return [torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)]


def get_init_inputs():
    return [10, 5, 2.0]
