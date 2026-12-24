import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    weight_ptr,
    x_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)
    d = tl.arange(0, BLOCK_D)
    mask = d < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask, other=0.0)
    result = (vals > 0.5).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * embedding_dim + d, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.weight = torch.empty(num_embeddings, embedding_dim)
        if padding_idx is not None:
            self.weight[padding_idx] = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            (x.shape[0], x.shape[1], self.embedding_dim),
            dtype=torch.bool,
            device=x.device,
        )
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        grid = (x.shape[0] * x.shape[1],)
        _embedding_gt_kernel[grid](
            self.weight,
            x,
            out,
            self.embedding_dim,
            BLOCK_D=BLOCK_D,
        )
        return out
