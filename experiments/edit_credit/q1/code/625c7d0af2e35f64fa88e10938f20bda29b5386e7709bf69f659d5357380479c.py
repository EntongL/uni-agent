import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(idx_ptr, w_ptr, out_ptr, N, D, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    i = tl.load(idx_ptr + pid)
    offs = i.to(tl.int64) * D + d
    val = tl.load(w_ptr + offs, mask=mask)
    tl.store(out_ptr + pid * D + d, val > 0.5, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        # Keep the reference embedding so its weight (and the padding_idx=0
        # zero row) is the exact parameter the evaluator compares against.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.embedding.weight
        D = w.shape[1]
        idx = x.contiguous()
        N = idx.numel()
        BLOCK_D = triton.next_power_of_2(D)
        out = torch.empty((N, D), dtype=torch.bool, device=x.device)
        _embed_gt_kernel[(N,)](idx, w, out, N, D, BLOCK_D=BLOCK_D)
        return out
