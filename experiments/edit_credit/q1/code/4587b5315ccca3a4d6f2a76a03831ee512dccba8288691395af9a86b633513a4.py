import torch
import triton
import triton.language as tl


@triton.jit
def _maxroll_kernel(x_ptr, out_ptr, R, C, S, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # destination row r; source row = (r - S) % R (torch.roll whole-tensor along last dim)
    src_r = (pid - S) % R
    xbase = x_ptr + src_r * C
    obase = out_ptr + pid * C
    for i in tl.range(0, C, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        y = tl.load(xbase + offs)
        ym = tl.maximum(y, M)
        tl.store(obase + offs, ym)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        out = out.contiguous()
        shape = x.shape
        last = shape[-1]
        rows = x.numel() // last
        shift = self.shift_amount % last
        x2d = x.view(rows, last)
        out2d = out.view(rows, last)
        BLOCK = 64
        grid = (rows,)
        _maxroll_kernel[grid](x2d, out2d, rows, last, shift, self.max_val, BLOCK_SIZE=BLOCK)
        return out.view(shape)
