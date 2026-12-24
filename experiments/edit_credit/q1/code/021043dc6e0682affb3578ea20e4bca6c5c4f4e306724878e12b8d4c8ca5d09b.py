import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight_ptr, x_ptr, target_ptr, out_ptr,
                          N, D, numel,
                          NUM_PROGRAMS: tl.constexpr,
                          BLOCK: tl.constexpr):
    # Fixed grid of NUM_PROGRAMS programs; loop over global element tiles.
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for base in range(pid * BLOCK, numel, stride * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < numel
        row = offs // D
        col = offs - row * D
        idx = tl.load(x_ptr + row, mask=m, other=0)
        emb = tl.load(weight_ptr + idx * D + col, mask=m, other=0.0)
        tgt = tl.load(target_ptr + offs, mask=m, other=0.0)
        diff = emb - tgt
        acc += tl.where(m, diff * diff, 0.0)
    total = tl.sum(acc, axis=0)
    tl.store(out_ptr + pid, total)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings

    def forward(self, x, target):
        N = x.shape[0]
        D = self.embedding_dim
        numel = N * D
        NUM_PROGRAMS = 256
        out = torch.empty(NUM_PROGRAMS, device=x.device, dtype=target.dtype)
        BLOCK = 128
        _embedding_mse_kernel[(NUM_PROGRAMS,)](
            self.embedding.weight, x, target, out,
            N, D, numel,
            NUM_PROGRAMS=NUM_PROGRAMS,
            BLOCK=BLOCK,
        )
        # MSELoss default reduction="mean": mean over all N*D elements.
        return out.sum() / numel
