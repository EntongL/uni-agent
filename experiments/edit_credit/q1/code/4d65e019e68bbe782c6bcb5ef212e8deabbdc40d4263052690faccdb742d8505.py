import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, dim0, dim1, dim2, dim3, shift1, shift2,
                     BLOCK: tl.constexpr):
    total = dim0 * dim1 * dim2 * dim3
    num_tiles = tl.cdiv(total, BLOCK)
    for t in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        offset = t * BLOCK
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total
        i3 = idx % dim3
        tmp = idx // dim3
        i2 = tmp % dim2
        tmp = tmp // dim2
        i1 = tmp % dim1
        i0 = tmp // dim1
        # torch.roll: out[i] = x[(i - shift) % dim]
        # Handle negative modulo: ((a % m) + m) % m
        src1 = ((i1 - shift1) % dim1 + dim1) % dim1
        src2 = ((i2 - shift2) % dim2 + dim2) % dim2
        src_idx = ((i0 * dim1 + src1) * dim2 + src2) * dim3 + i3
        val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        result = tl.sin(val)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        dim0, dim1, dim2, dim3 = x.shape
        s = self.shift_amount
        shift1 = int(s[0])
        shift2 = int(s[1])
        BLOCK = 1024
        grid = (256,)
        _roll_sin_kernel[grid](
            x, out, dim0, dim1, dim2, dim3, shift1, shift2,
            BLOCK=BLOCK,
        )
        return out
