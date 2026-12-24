import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    num_rows,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(weight_ptr + idx * N + offs, mask=mask)
    res = (vals > 0.5).to(tl.int8)
    tl.store(out_ptr + row * N + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        idx = x.reshape(-1)
        num_rows = idx.numel()
        N = weight.shape[1]
        out = torch.empty((num_rows, N), dtype=torch.bool, device=weight.device)
        BLOCK_N = triton.next_power_of_2(N)
        _embed_gt_kernel[(num_rows,)](weight, idx, out, num_rows, N, BLOCK_N=BLOCK_N)
        return out.view(x.shape)
