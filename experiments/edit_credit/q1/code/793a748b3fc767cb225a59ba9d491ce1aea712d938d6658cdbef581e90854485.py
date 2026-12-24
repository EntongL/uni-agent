import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_kernel(weight_ptr, idx_ptr, out_ptr, max_norm,
                       R, NUM_DIM,
                       BLOCK_D: tl.constexpr):
    r_offs = tl.arange(0, R)
    idx = tl.load(idx_ptr + r_offs)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < NUM_DIM
    w_ptrs = weight_ptr + idx[:, None] * NUM_DIM + d_offs[None, :]
    w = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0)
    w = tl.minimum(w, max_norm)
    tl.store(out_ptr + r_offs[:, None] * NUM_DIM + d_offs[None, :], w, mask=d_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = float(max_norm)
        w = torch.randn((num_embeddings, embedding_dim))
        self.register_buffer('weight', w)

    def forward(self, x):
        NUM_DIM = self.embedding_dim
        R = x.numel()
        leading = x.shape[:-1] if x.dim() > 1 else ()
        out = self.weight.new_empty(leading + (R, NUM_DIM))
        BLOCK_D = triton.next_power_of_2(max(1, NUM_DIM))
        _embed_clip_kernel[(1,)](
            self.weight, x, out, self.max_norm,
            R, NUM_DIM,
            BLOCK_D=BLOCK_D,
        )
        return out.reshape(x.shape + (NUM_DIM,))


def get_inputs():
    return [torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)]


def get_init_inputs():
    return [10, 5, 2.0]
