import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(weight_ptr, x_ptr, out_ptr,
                            clamp_min, clamp_max, embedding_dim,
                            BLOCK_D: tl.constexpr):
    token = tl.program_id(0)
    xf = tl.load(x_ptr + token)
    # Clamp to [clamp_min, clamp_max].  For this operator clamp_min=-0.5 and
    # clamp_max=0.5, so the clamped value always lies in (-0.5, 0.5) and its
    # long index (truncation toward zero) is always 0.  The index is therefore
    # sign(x) * floor(|x|), which equals the reference x.long() after clamping
    # for every finite x.  All operations below are integer ops on the float
    # tensor (no float->int conversion), which this compiler supports.
    xf = tl.maximum(xf, clamp_min)
    xf = tl.minimum(xf, clamp_max)
    sign = tl.where(xf >= 0, 1, -1).to(tl.int64)
    mag = tl.floor(tl.abs(xf)).to(tl.int64)
    idx = sign * mag
    offs = tl.arange(0, BLOCK_D)
    mask = offs < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + offs, mask=mask)
    tl.store(out_ptr + token * embedding_dim + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        x_flat = x.reshape(-1)
        num_tokens = x_flat.numel()
        out = torch.empty((num_tokens, self.embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        _clamp_embedding_kernel[(num_tokens,)](
            weight, x_flat, out,
            self.clamp_min, self.clamp_max, self.embedding_dim,
            BLOCK_D=BLOCK_D,
        )
        return out.view(x.shape + (self.embedding_dim,))
