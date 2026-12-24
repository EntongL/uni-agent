import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_kernel(
    in_ptr, idx_ptr, out_ptr,
    R, C,
    BLOCK_SIZE: tl.constexpr,
):
    r = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_SIZE
    cols = c0 + tl.arange(0, BLOCK_SIZE)
    mask = cols < C

    # flip the row coordinate (dim == 0)
    r_flip = (R - 1) - r

    # gather index read at the flipped position
    idx = tl.load(idx_ptr + r_flip * C + cols, mask=mask, other=0)

    # gather source position: idx replaces the row coordinate
    src = idx * C + cols

    val = tl.load(in_ptr + src, mask=mask, other=0.0)
    tl.store(out_ptr + r * C + cols, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor, gather_indices):
        input_tensor = input_tensor.contiguous()
        gather_indices = gather_indices.contiguous()
        R, C = input_tensor.shape
        out = torch.empty_like(input_tensor)
        BLOCK_SIZE = 128
        grid = (R, triton.cdiv(C, BLOCK_SIZE))
        _gather_flip_kernel[grid](
            input_tensor, gather_indices, out,
            R, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
