import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(x_ptr, out_ptr, dim0, dim1, dim2, dim3):
    # Total elements
    total = dim0 * dim1 * dim2 * dim3
    pid = tl.program_id(0)
    # Each program handles a chunk of flattened indices
    # We flip on dims [0, 1], so for a flattened index i in output,
    # we need to find the corresponding input index.
    # Output shape is (dim0, dim1, dim2, dim3)
    # flip on dim 0 and dim1 means:
    #   out[i0, i1, i2, i3] = in[dim0-1-i0, dim1-1-i1, i2, i3]
    # Flattened output index: i = i0*(dim1*dim2*dim3) + i1*(dim2*dim3) + i2*dim3 + i3
    # We iterate over output flattened indices and compute input indices.

    # Use a tile-based approach
    TILE = 256
    for offset in range(0, total, TILE * tl.num_programs(0)):
        idx = offset + pid * TILE + tl.arange(0, TILE)
        mask = idx < total

        # Decompose output flattened index
        i3 = idx % dim3
        i2 = (idx // dim3) % dim2
        i1 = (idx // (dim2 * dim3)) % dim1
        i0 = idx // (dim1 * dim2 * dim3)

        # Compute input indices (flip dim0 and dim1)
        in_i0 = dim0 - 1 - i0
        in_i1 = dim1 - 1 - i1

        # Flattened input index
        in_idx = in_i0 * (dim1 * dim2 * dim3) + in_i1 * (dim2 * dim3) + i2 * dim3 + i3

        vals = tl.load(x_ptr + in_idx, mask=mask, other=0.0)
        vals = tl.minimum(tl.maximum(vals, -1.0), 1.0)
        tl.store(out_ptr + idx, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        shape = x.shape
        # Ensure at least 4 dims for the kernel
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        total = dim0 * dim1 * dim2 * dim3
        grid = (1,)
        _flip_clip_kernel[grid](x, out, dim0, dim1, dim2, dim3)
        return out
