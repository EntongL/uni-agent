import torch
import triton
import triton.language as tl


@triton.jit
def _maxroll_kernel(x_ptr, out_ptr, N, S, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * N
    obase = out_ptr + pid * N
    for i in tl.range(0, N, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs)
        xm = tl.maximum(x, S)
        # roll along last dim (length N) by shifts=S:
        # out[i] = in[(i - S) % N]
        src = (offs - S) % N
        y = tl.load(base + src)
        ym = tl.maximum(y, S)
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
        _maxroll_kernel[grid](x2d, out2d, last, shift, BLOCK_SIZE=BLOCK)
        return out.view(shape)
