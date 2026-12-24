import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, n0, n1, n2, n3, shift1, shift2,
                     BLOCK: tl.constexpr):
    # x shape: (n0, n1, n2, n3); roll shifts (shift1, shift2) on dims (1, 2)
    total = n0 * n1 * n2 * n3
    for base in range(0, total, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        i3 = idx % n3
        rem = idx // n3
        i2 = rem % n2
        rem = rem // n2
        i1 = rem % n1
        i0 = rem // n1
        # rolled source indices on dims 1, 2
        src1 = (i1 - shift1) % n1
        src2 = (i2 - shift2) % n2
        src_idx = ((i0 * n1 + src1) * n2 + src2) * n3 + i3
        val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        tl.store(out_ptr + idx, tl.sin(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        n0, n1, n2, n3 = x.shape
        shift1, shift2 = self.shift_amount
        BLOCK = 4096
        grid = (256,)
        _roll_sin_kernel[grid](
            x, out, n0, n1, n2, n3, shift1, shift2,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
