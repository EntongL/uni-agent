import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_any_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    r = tl.rsqrt(x)
    # rsqrt of a finite nonzero value is nonzero; any over the row
    result = tl.max(tl.where(r != 0, 1, 0), axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last = shape[-1]
        out_shape = shape[:-1]
        out = torch.empty(out_shape, dtype=torch.bool, device=x.device)
        rows = out.numel()
        BLOCK = triton.next_power_of_2(last)
        _rsqrt_any_kernel[(rows,)](x, out, last, BLOCK=BLOCK)
        return out
