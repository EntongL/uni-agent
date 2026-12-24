import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight_ptr, x_ptr, target_ptr, out_ptr,
                          numel,
                          D,
                          BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(x_ptr + pid)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    # Gather the embedding row for this index (weight is [num_embeddings, D]).
    emb = tl.load(weight_ptr + idx * D + offs_d, mask=mask_d, other=0.0)
    tgt = tl.load(target_ptr + pid * D + offs_d, mask=mask_d, other=0.0)
    diff = emb - tgt
    per_row = tl.sum(diff * diff, axis=0)
    # MSELoss reduction="mean" divides the total by N*D == numel.
    tl.store(out_ptr + pid, per_row / numel)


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
        per_elem = torch.empty(N, device=x.device, dtype=target.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        _embedding_mse_kernel[(N,)](
            self.embedding.weight, x, target, per_elem,
            numel,
            D,
            BLOCK_D=BLOCK_D,
        )
        # MSELoss default reduction="mean": mean over all N*D elements.
        return per_elem.sum()
