import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight_ptr, x_ptr, target_ptr, out_ptr,
                          N, D,
                          NUM_PROGRAMS: tl.constexpr,
                          BLOCK_D: tl.constexpr):
    # Fixed grid of NUM_PROGRAMS programs; each loops over its strided rows.
    base = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for row in range(0, N, NUM_PROGRAMS):
        idx = tl.load(x_ptr + row)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        emb = tl.load(weight_ptr + idx * D + offs_d, mask=mask_d, other=0.0)
        tgt = tl.load(target_ptr + row * D + offs_d, mask=mask_d, other=0.0)
        diff = emb - tgt
        base += diff * diff
    # MSELoss reduction="mean": sum over all N*D elements / (N*D).
    total = tl.sum(base, axis=0)
    loss = total / (N.to(tl.float32) * D.to(tl.float32))
    tl.store(out_ptr + tl.program_id(0), loss)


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
        NUM_PROGRAMS = 256
        BLOCK_D = triton.next_power_of_2(D)
        buf = torch.empty(NUM_PROGRAMS, device=x.device, dtype=target.dtype)
        _embedding_mse_kernel[(NUM_PROGRAMS,)](
            self.embedding.weight, x, target, buf,
            N, D,
            NUM_PROGRAMS=NUM_PROGRAMS,
            BLOCK_D=BLOCK_D,
        )
        return buf[:1]
