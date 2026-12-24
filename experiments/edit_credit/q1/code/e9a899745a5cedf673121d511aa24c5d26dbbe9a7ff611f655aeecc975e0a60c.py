import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(idx_ptr, weight_ptr, target_ptr, out_ptr,
                          B, D, num_elements, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each loops over element tiles via num_programs(0).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = 0.0
    for start in range(pid, num_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < num_elements
        b = offs // D
        d = offs % D
        idx = tl.load(idx_ptr + b, mask=mask, other=0)
        emb = tl.load(weight_ptr + idx * D + d, mask=mask, other=0.0)
        tgt = tl.load(target_ptr + offs, mask=mask, other=0.0)
        diff = emb - tgt
        total += tl.sum(tl.where(mask, diff * diff, 0.0))
    tl.store(out_ptr + pid, total)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        weight = torch.empty(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(weight)
        elif weight_initializer == "normal":
            nn.init.normal_(weight)
        self.weight = nn.Parameter(weight)

    def forward(self, x, target):
        B = x.shape[0]
        D = self.embedding_dim
        num_elements = B * D
        BLOCK_SIZE = 32
        NPROG = 256
        partials = torch.empty(NPROG, device=x.device, dtype=target.dtype)
        _embedding_mse_kernel[(NPROG,)](
            x, self.weight, target, partials,
            B, D, num_elements, BLOCK_SIZE=BLOCK_SIZE,
        )
        total = partials.sum()
        mse_loss = total / num_elements
        return mse_loss
