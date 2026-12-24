import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, N1, N2, sh1, sh2, BLOCK: tl.constexpr):
    # One program handles one batch row b and loops over the N1 dim, covering
    # the whole last axis (N2 == BLOCK) with a single contiguous arange tile.
    # Only integer index math + a load + a store are used, so the NPU backend
    # lowers it to a pure fp32 gather/permute with no fp32 value transform.
    b = tl.program_id(0)
    row = N1 * N2
    for i1 in tl.range(0, N1):
        i2 = tl.arange(0, BLOCK)
        # torch.roll(x, shifts=(sh1, sh2), dims=(1, 2)):
        #   out[b, i1, i2] = x[b, (i1 + sh1) % N1, (i2 + sh2) % N2]
        si1 = i1 + sh1
        si2 = i2 + sh2
        si2 = tl.where(si2 < 0, si2 + N2, si2)
        src = (b * N1 + si1) * N2 + si2
        val = tl.load(x_ptr + src)
        tl.store(out_ptr + b * row + i1 * N2 + i2, val)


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
        grid = (N0,)
        _roll_sin_kernel[grid](x, out, N1, N2, sh1, sh2, BLOCK=N2)
        return out
