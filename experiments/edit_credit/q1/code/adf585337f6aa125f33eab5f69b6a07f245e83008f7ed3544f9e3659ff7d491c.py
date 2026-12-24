import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, n0, n1, n2, shift1, shift2, BLOCK: tl.constexpr):
    # x shape: (n0, n1, n2), roll along dims (1,2) by (shift1, shift2)
    pid = tl.program_id(0)
    # total elements along dim1*dim2
    inner = n1 * n2
    # each program handles a chunk of the flattened (n1,n2) plane for a given n0
    # Use 2D tiling over (n1, n2)
    # Total programs grid covers n0 * (n1*n2 / BLOCK)
    # Simpler: flatten all, compute index
    total = n0 * n1 * n2
    # loop with num_programs
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose idx into (i0, i1, i2)
        i2 = idx % n2
        i1 = (idx // n2) % n1
        i0 = idx // (n1 * n2)
        # source index for roll: out[i0,i1,i2] = sin(x[i0, (i1-shift1)%n1, (i2-shift2)%n2])
        src_i1 = (i1 - shift1) % n1
        src_i2 = (i2 - shift2) % n2
        src_idx = i0 * n1 * n2 + src_i1 * n2 + src_i2
        val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        result = tl.sin(val)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        n0, n1, n2 = x.shape
        shift1, shift2 = self.shift_amount
        BLOCK = 1024
        grid = (256,)
        _roll_sin_kernel[grid](
            x, out, n0, n1, n2, shift1, shift2,
            BLOCK=BLOCK,
        )
        return out
