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
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    r0 = tl.program_id(0) * BLOCK_R
    c0 = tl.program_id(1) * BLOCK_N

    r = r0 + tl.arange(0, BLOCK_R)
    c = c0 + tl.arange(0, BLOCK_N)
    rmask = r < num_rows
    cmask = c < N

    idx = tl.load(idx_ptr + r, mask=rmask, other=0)
    # 2D gather: out[r, c] = weight[idx[r], c]
    base = idx[:, None] * N + c[None, :]
    vals = tl.load(weight_ptr + base, mask=rmask[:, None] & cmask[None, :])
    res = (vals > 0.5).to(tl.int8)
    tl.store(out_ptr + r[:, None] * N + c[None, :], res,
             mask=rmask[:, None] & cmask[None, :])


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

        BLOCK_N = 32
        BLOCK_R = 128 // BLOCK_N
        grid = (triton.cdiv(num_rows, BLOCK_R), triton.cdiv(N, BLOCK_N))
        _embed_gt_kernel[grid](weight, idx, out, num_rows, N,
                               BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N)
        return out.view(x.shape + (N,))
