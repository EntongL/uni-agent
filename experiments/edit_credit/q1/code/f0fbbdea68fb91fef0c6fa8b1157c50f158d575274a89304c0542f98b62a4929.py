import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    X_ptr,
    Out_ptr,
    n_elements,
    clip_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(X_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)

    # x has shape (N,) with row-major stride 1. Output has shape (3, N)
    # with the same row-major layout, so out[3, i, j] == x[i, j]
    # (stack along dim 0 of a 2D tensor).
    out = tl.broadcast_to(x[None, :], (3, BLOCK_SIZE))
    out_ptrs = Out_ptr + tl.arange(0, 3)[:, None] * n_elements + offs[None, :]
    tl.store(out_ptrs, out, mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        ndim = x.dim()
        n = x.numel()

        if ndim == 2 and self.stack_dimension in (0, 2):
            out = torch.empty((3, n), device=x.device, dtype=x.dtype)
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _clip_stack_kernel[grid](x, out, n, self.clip_value, BLOCK_SIZE=BLOCK_SIZE)
            if self.stack_dimension == 0:
                return out.view(3, x.shape[0], x.shape[1])
            return out.view(x.shape[0], x.shape[1], 3)

        # Fallback for other dims / stack dimensions: use torch for reshape,
        # but keep clip+stack semantics.
        xc = torch.clip(x, min=-self.clip_value, max=self.clip_value)
        return torch.stack([xc, xc, xc], dim=self.stack_dimension)
