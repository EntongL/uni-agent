import torch
import triton
import triton.language as tl


@triton.jit
def _roll_gather_kernel(x_ptr, out_ptr, N1, N2, sh1, sh2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Flat row-major index over the whole (N0, N1, N2) tensor.
    i2 = offs % N2
    i1 = (offs // N2) % N1
    b = offs // (N1 * N2)
    # torch.roll(x, shifts=(sh1, sh2), dims=(1, 2)):
    #   out[b, i1, i2] = x[b, (i1 + sh1) % N1, (i2 + sh2) % N2]
    # Integer-only index math keeps this a pure int32 gather on the NPU backend.
    si1 = i1 + sh1
    si2 = i2 + sh2
    si1 = tl.where(si1 < 0, si1 + N1, si1)
    si2 = tl.where(si2 < 0, si2 + N2, si2)
    src = b * (N1 * N2) + si1 * N2 + si2
    val = tl.load(x_ptr + src)
    tl.store(out_ptr + offs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        permuted = torch.empty_like(x)
        N1 = x.shape[1]
        N2 = x.shape[2]
        sh1 = int(self.shift_amount[0])
        sh2 = int(self.shift_amount[1])
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        # Triton performs the roll (circular shift) as an integer gather.
        _roll_gather_kernel[grid](x, permuted, N1, N2, sh1, sh2, BLOCK_SIZE=BLOCK_SIZE)
        # torch.sin matches the reference exactly and stays in fp32; tl.sin is
        # lowered to bf16 on the Ascend backend, which corrupts the values.
        return torch.sin(permuted)
