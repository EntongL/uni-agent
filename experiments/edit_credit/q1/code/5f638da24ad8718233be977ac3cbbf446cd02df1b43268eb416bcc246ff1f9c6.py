import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, N1, N2, sh1, sh2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # offs indexes the (N1, N2) plane of each batch (row-major); the roll
    # depends only on the dim-1/dim-2 indices, so the same mapping applies
    # to every batch plane of the flattened tensor.
    i1 = offs // N2
    i2 = offs % N2
    # torch.roll(x, shifts=(sh1, sh2), dims=(1, 2)):
    #   out[i1, i2] = x[(i1 + sh1) % N1, (i2 + sh2) % N2]
    si1 = i1 + sh1
    si2 = i2 + sh2
    si1 = tl.where(si1 < 0, si1 + N1, si1)
    si2 = tl.where(si2 < 0, si2 + N2, si2)
    src = si1 * N2 + si2
    val = tl.load(x_ptr + src)
    tl.store(out_ptr + offs, tl.sin(val))


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N1 = x.shape[1]
        N2 = x.shape[2]
        sh1 = int(self.shift_amount[0])
        sh2 = int(self.shift_amount[1])
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_sin_kernel[grid](
            x, out, N1, N2, sh1, sh2, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
