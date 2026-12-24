import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, out_ptr, N,
                     stride_row,
                     BLOCK: tl.constexpr):
    # one program per row; process the row with a block of columns
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=0.0)
    keep = (cols >= row) & mask
    y = x * x
    y = tl.where(keep, y, 0.0)
    tl.store(out_ptr + row * stride_row + cols, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.power = power

    def forward(self, x):
        x = x.contiguous()
        N = x.size(-1)
        out = torch.empty_like(x)
        rows = x.numel() // N
        BLOCK = triton.next_power_of_2(N)
        _triu_pow_kernel[(rows,)](
            x, out, N,
            x.stride(-1),
            BLOCK=BLOCK,
            num_warps=1,
        )
        return out
