import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    weight_ptr, indices_ptr, out_ptr,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    dim_offs = tl.arange(0, BLOCK_DIM)
    mask = dim_offs < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim_offs, mask=mask, other=0.0)
    result = (vals > 0.5).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * embedding_dim + dim_offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.weight = torch.randn(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if weight.device != x.device:
            weight = weight.to(x.device)
            self.weight = weight
        x = x.reshape(-1).contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        total_rows = x.numel()
        grid = (total_rows,)
        _embedding_gt_kernel[grid](
            weight, x, out,
            self.embedding_dim,
            BLOCK_DIM=triton.next_power_of_2(self.embedding_dim),
        )
        return out
