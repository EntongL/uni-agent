import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,      # *f32 [num_embeddings, embedding_dim]
    indices_ptr,     # *i64 [N]
    out_ptr,         # *f32 [N, embedding_dim]
    num_embeddings,
    embedding_dim,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_E)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask)
    vals = tl.abs(vals)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # Same weight layout as nn.Embedding so the reference and candidate
        # share identical (random) weights and can be compared exactly.
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )

    def forward(self, x):
        x = x.reshape(-1)
        N = x.numel()
        D = self.embedding_dim
        out = torch.empty(N, D, dtype=self.weight.dtype, device=x.device)
        if N > 0:
            BLOCK_E = triton.next_power_of_2(D)
            _embedding_abs_kernel[(N,)](
                self.weight,
                x,
                out,
                self.num_embeddings,
                D,
                BLOCK_E=BLOCK_E,
            )
        return out
