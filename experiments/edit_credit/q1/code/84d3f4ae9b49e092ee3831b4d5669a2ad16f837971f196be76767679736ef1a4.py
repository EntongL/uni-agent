import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, dim0, dim1, dim2, shift1, shift2, BLOCK: tl.constexpr):
    # x shape: (dim0, dim1, dim2, dim3)
    # roll along dims (1, 2) by (shift1, shift2)
    # out[i, j, k, l] = sin(x[i, (j - shift1) % dim1, (k - shift2) % dim2, l])
    total = dim0 * dim1 * dim2 * 256
    pid = tl.program_id(0)
    # loop over tiles of BLOCK elements in flattened (i, j, k) space, l handled inside
    # We process one (i, j, k) slice at a time over all l (256)
    num_slices = dim0 * dim1 * dim2
    for s in range(pid, num_slices, tl.num_programs(0)):
        i = s // (dim1 * dim2)
        rem = s % (dim1 * dim2)
        j = rem // dim2
        k = rem % dim2
        src_j = (j - shift1) % dim1
        src_k = (k - shift2) % dim2
        # load row of 256 elements
        l = tl.arange(0, 256)
        vals = tl.load(x_ptr + ((i * dim1 + src_j) * dim2 + src_k) * 256 + l)
        tl.store(out_ptr + s * 256 + l, tl.sin(vals))


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        dim0, dim1, dim2, dim3 = x.shape
        grid = (256,)
        _roll_sin_kernel[grid](
            x, out, dim0, dim1, dim2,
            self.shift_amount[0], self.shift_amount[1],
            BLOCK=256,
        )
        return out
