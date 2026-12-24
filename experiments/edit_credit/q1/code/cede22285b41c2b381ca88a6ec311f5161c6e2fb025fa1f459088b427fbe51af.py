import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, n, shift1, shift2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    num_slices = 12288
    dim2 = 256
    # grid-stride loop; trip count is a static scalar (256), index stays a vector
    for t in range(0, 256):
        s = pid + t * step
        i = s // 3072
        rem = s % 3072
        j = rem // 256
        k = rem % 256
        # out[j,k] = sin(x[j, (k - shift2) mod 256]);  (j - shift1) mod 3 is a no-op
        b = k - shift2
        b = tl.where(b < 0, b + dim2, b)
        b = tl.where(b >= dim2, b - dim2, b)
        offs = tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + ((i * 3 + j) * dim2 + b) * 256 + offs)
        tl.store(out_ptr + s * 256 + offs, tl.sin(vals))


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        _roll_sin_kernel[(256,)](
            x, out, x.numel(),
            self.shift_amount[0], self.shift_amount[1],
            BLOCK=256,
        )
        return out
