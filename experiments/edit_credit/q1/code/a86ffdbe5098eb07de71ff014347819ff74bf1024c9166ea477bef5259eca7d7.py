import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mean_kernel(
    x_ptr,
    indices_ptr,
    out_ptr,
    batch_size,
    in_features,
    gather_dim,
    num_gather,
    BLOCK_IN: tl.constexpr,
    BLOCK_GATHER: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= batch_size:
        return

    if gather_dim == 1:
        # x is [batch, in_features]; indices is [batch, num_gather]
        # gather along dim 1, then mean along dim 1
        idx_off = tl.arange(0, BLOCK_GATHER)
        idx_mask = idx_off < num_gather
        idx = tl.load(indices_ptr + row * num_gather + idx_off, mask=idx_mask, other=0)
        # gather: x[row, idx]
        vals = tl.load(x_ptr + row * in_features + idx, mask=idx_mask, other=0.0)
        result = tl.sum(vals, axis=0) / num_gather
        tl.store(out_ptr + row, result)
    else:
        # gather_dim == 0: x is [in_features, batch]; indices is [num_gather, batch]
        # gather along dim 0, then mean along dim 0
        col = tl.arange(0, BLOCK_IN)
        col_mask = col < in_features
        idx = tl.load(indices_ptr + row + col * num_gather, mask=col_mask, other=0)
        vals = tl.load(x_ptr + idx * batch_size + row, mask=col_mask, other=0.0)
        result = tl.sum(vals, axis=0) / in_features
        tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, dim: int, input_size: tuple):
        super().__init__()
        self.dim = dim
        self.input_size = input_size

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        in_features = x.shape[1]
        num_gather = indices.shape[1]

        out = torch.empty(batch_size, dtype=x.dtype, device=x.device)

        BLOCK_IN = 128
        BLOCK_GATHER = 32

        grid = (batch_size,)
        _gather_mean_kernel[grid](
            x,
            indices,
            out,
            batch_size,
            in_features,
            self.dim,
            num_gather,
            BLOCK_IN=BLOCK_IN,
            BLOCK_GATHER=BLOCK_GATHER,
        )
        return out
