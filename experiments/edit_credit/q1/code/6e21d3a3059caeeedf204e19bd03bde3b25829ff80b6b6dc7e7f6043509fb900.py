import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    indices_ptr, table_ptr, out_ptr,
    embedding_dim, num_tokens,
    BLOCK_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    idx = tl.load(indices_ptr + token)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(table_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    result = vals > 0.5
    tl.store(out_ptr + token * embedding_dim + cols, result.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _embedding_gt_loop_kernel(
    indices_ptr, table_ptr, out_ptr,
    embedding_dim, num_tokens,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    for token in range(pid, num_tokens, nprog):
        idx = tl.load(indices_ptr + token)
        vals = tl.load(table_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
        result = vals > 0.5
        tl.store(out_ptr + token * embedding_dim + cols, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape + (self._embedding_dim,), dtype=torch.bool, device=x.device)
        table = self.embedding.weight
        num_tokens = x.numel()
        if num_tokens >= 256:
            grid = (256,)
            kernel = _embedding_gt_loop_kernel
        else:
            grid = (num_tokens,)
            kernel = _embedding_gt_kernel
        BLOCK_DIM = triton.next_power_of_2(self._embedding_dim)
        kernel[grid](x, table, out, self._embedding_dim, num_tokens, BLOCK_DIM=BLOCK_DIM)
        return out
