import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_kernel(
    in_ptr, idx_ptr, out_ptr,
    R, C,
    dim,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (R * C)

    if dim == 0:
        r = offs // C
        c = offs % C
        r_src = (R - 1) - r
        idx = tl.load(idx_ptr + r_src * C + c, mask=mask, other=0)
        val = tl.load(in_ptr + idx * C + c, mask=mask, other=0.0)
    else:
        r = offs // C
        c = offs % C
        c_src = (C - 1) - c
        idx = tl.load(idx_ptr + r * C + c_src, mask=mask, other=0)
        val = tl.load(in_ptr + r * C + idx, mask=mask, other=0.0)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor, gather_indices):
        input_tensor = input_tensor.contiguous()
        gather_indices = gather_indices.contiguous()
        R, C = input_tensor.shape
        out = torch.empty_like(input_tensor)
        total = R * C
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _gather_flip_kernel[grid](
            input_tensor, gather_indices, out,
            R, C, self.dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
