import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_kernel(input_ptr, indices_ptr, output_ptr,
                         dim, rows, cols,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = j < cols
    # flip along dim: read from reversed column position
    flipped_j = cols - 1 - j
    flipped_idx = tl.load(indices_ptr + row * cols + flipped_j, mask=mask, other=0)
    val = tl.load(input_ptr + flipped_idx * rows + row, mask=mask, other=0)
    tl.store(output_ptr + row * cols + j, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor, gather_indices):
        rows, cols = input_tensor.shape
        output = torch.empty_like(input_tensor)
        BLOCK = 16
        grid = (rows, (cols + BLOCK - 1) // BLOCK)
        _gather_flip_kernel[grid](
            input_tensor, gather_indices, output,
            self.dim, rows, cols,
            BLOCK=BLOCK,
        )
        return output
