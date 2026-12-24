import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, N0, N1, N2, sh1, sh2,
                 BN0: tl.constexpr, BN1: tl.constexpr, BN2: tl.constexpr):
    # One program handles one tile (b0, i1, i2) of the (N0, N1, N2) tensor.
    # BN0/BN1/BN2 are constexpr (256) so tl.arange needs no runtime argument.
    # Only integer index math + a load + a store are used: a pure fp32
    # circular-shift (torch.roll) gather over dims (1, 2), no value transform.
    b0 = tl.program_id(0)
    i1 = tl.program_id(1)
    i2 = tl.program_id(2)
    rb = b0 * BN0 + tl.arange(0, BN0)
    ri1 = i1 * BN1 + tl.arange(0, BN1)
    ri2 = i2 * BN2 + tl.arange(0, BN2)
    # torch.roll(x, shifts=(sh1, sh2), dims=(1, 2)):
    #   out[b, i1, i2] = x[b, (i1 + sh1) % N1, (i2 + sh2) % N2]
    si1 = ri1 + sh1
    si1 = tl.where(si1 < 0, si1 + N1, si1)
    si2 = ri2 + sh2
    si2 = tl.where(si2 < 0, si2 + N2, si2)
    src = rb[:, None, None] * (N1 * N2) + si1[None, :, None] * N2 + si2[None, None, :]
    val = tl.load(x_ptr + src)
    dst = rb[:, None, None] * (N1 * N2) + ri1[None, :, None] * N2 + ri2[None, None, :]
    tl.store(out_ptr + dst, val)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N0 = x.shape[0]
        N1 = x.shape[1]
        N2 = x.shape[2]
        sh1 = int(self.shift_amount[0])
        sh2 = int(self.shift_amount[1])
        BN0, BN1, BN2 = 256, 256, 256
        grid = (triton.cdiv(N0, BN0), triton.cdiv(N1, BN1), triton.cdiv(N2, BN2))
        _roll_kernel[grid](x, out, N0, N1, N2, sh1, sh2,
                           BN0=BN0, BN1=BN1, BN2=BN2)
        return out
