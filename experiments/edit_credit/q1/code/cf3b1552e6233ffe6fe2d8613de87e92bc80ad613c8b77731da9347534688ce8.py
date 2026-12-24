import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(x_ptr, out_ptr, R, C, BLOCK_SIZE: tl.constexpr):
    # Each program handles one column c (inner index).
    # cumsum along dim 0: out[r, c] = sum_{i=0..r} cos(x[i, c])
    c = tl.program_id(0)
    # base offset for this column element: row-major, x[r, c] is at r*C + c
    acc = 0.0
    for r in range(R):
        off = r * C + c
        xv = tl.load(x_ptr + off)
        cv = tl.cos(xv)
        acc += cv
        tl.store(out_ptr + off, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 1:
            R = x.shape[0]
            C = 1
            x2 = x.view(R, C)
        else:
            R = x.shape[0]
            C = x.numel() // R
            x2 = x.view(R, C)
        out = torch.empty_like(x2)
        _cos_cumsum_kernel[(C,)](x2, out, R, C, BLOCK_SIZE=1)
        return out.view(shape)
