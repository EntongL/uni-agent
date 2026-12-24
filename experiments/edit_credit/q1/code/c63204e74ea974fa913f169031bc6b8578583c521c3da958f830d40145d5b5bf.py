import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, n0, n1, n2, n3, shift1, shift2, BLOCK: tl.constexpr):
    # x shape: (n0, n1, n2, n3); out[i0,i1,i2,i3] = sin(x[i0,(i1-s1)%n1,(i2-s2)%n2,i3])
    pid = tl.program_id(0)
    pcount = tl.num_programs(0)
    n = n0 * n1 * n2 * n3
    # Each program owns one contiguous slice of the flattened tensor.
    # The bounds depend on the loop-invariant `pid`, so every program keeps
    # its own distinct range even under aggressive compiler CSE.
    for lo in range(pid * BLOCK, (pid + 1) * BLOCK, BLOCK):
        i = lo + tl.arange(0, BLOCK)
        m = i < n
        i3 = i % n3
        i2 = (i // n3) % n2
        i1 = (i // (n2 * n3)) % n1
        i0 = i // (n1 * n2 * n3)
        src_i1 = (i1 - shift1) % n1
        src_i2 = (i2 - shift2) % n2
        src = ((i0 * n1 + src_i1) * n2 + src_i2) * n3 + i3
        v = tl.load(x_ptr + src, mask=m, other=0.0)
        tl.store(out_ptr + i, tl.sin(v), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        n0, n1, n2, n3 = x.shape
        shift1, shift2 = self.shift_amount
        BLOCK = 1024
        grid = (256,)
        _roll_sin_kernel[grid](
            x, out, n0, n1, n2, n3, shift1, shift2,
            BLOCK=BLOCK,
        )
        return out
