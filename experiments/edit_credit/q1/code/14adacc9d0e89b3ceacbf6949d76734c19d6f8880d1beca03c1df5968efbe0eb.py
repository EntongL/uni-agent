import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_partial_kernel(idx_ptr, weight_ptr, target_ptr, part_ptr,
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
    tl.store(part_ptr + pid, total)


@triton.jit
def _mean_kernel(part_ptr, out_ptr, NPROG, inv_n):
    # Single program: sum the 256 per-program partials and divide by num_elements.
    pid = tl.program_id(0)
    offs = tl.arange(0, 256)
    mask = offs < NPROG
    vals = tl.load(part_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    tl.store(out_ptr + pid, s * inv_n)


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
        dev = x.device
        part = torch.empty(NPROG, device=dev, dtype=target.dtype)
        out = torch.empty(1, device=dev, dtype=target.dtype)
        _embedding_mse_partial_kernel[(NPROG,)](
            x, self.weight, target, part,
            B, D, num_elements, BLOCK_SIZE=BLOCK_SIZE,
        )
        _mean_kernel[(1,)](part, out, NPROG, 1.0 / num_elements)
        return out
