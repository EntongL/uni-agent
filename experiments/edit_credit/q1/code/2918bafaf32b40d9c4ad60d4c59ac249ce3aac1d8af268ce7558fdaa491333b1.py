import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    x_ptr, w_ptr, out_ptr,
    embedding_dim, total,
    BLOCK_X: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    x0 = pid * BLOCK_X
    x_end = tl.minimum(x0 + BLOCK_X, total)
    cols = tl.arange(0, BLOCK_N)
    for i in range(x0, x_end, BLOCK_X):
        idx = tl.load(x_ptr + i)
        vals = tl.load(w_ptr + idx * embedding_dim + cols)
        out = (vals > 0.5).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + i * embedding_dim + cols, out)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.embedding.weight
        out = torch.empty(
            (x.shape[0], x.shape[1], self.embedding_dim),
            dtype=torch.bool, device=x.device,
        )
        total = x.numel()
        BLOCK_N = self.embedding_dim
        BLOCK_X = 64
        grid = (total // BLOCK_X,)
        _embedding_gt_kernel[grid](
            x, w, out,
            self.embedding_dim, total,
            BLOCK_X=BLOCK_X, BLOCK_N=BLOCK_N,
        )
        return out
