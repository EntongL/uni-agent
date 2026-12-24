import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    R, D1, D2, D3,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)          # output row in [0, N*R)
    in_row = row // R               # source row in [0, N)
    offs = tl.arange(0, BLOCK)      # flattened element index within one row
    total = D1 * D2 * D3
    mask = offs < total
    src = x_ptr + in_row * total + offs
    dst = out_ptr + row * total + offs
    val = tl.load(src, mask=mask)
    tl.store(dst, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_times
        shape = list(x.shape)
        N = shape[0]
        if len(shape) == 1:
            D1 = 1
            D2 = 1
            D3 = 1
        elif len(shape) == 2:
            D1 = shape[1]
            D2 = 1
            D3 = 1
        else:
            D1 = shape[1]
            D2 = shape[2]
            D3 = shape[3]
        total = D1 * D2 * D3
        out = torch.empty((N * R,) + tuple(shape[1:]), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(total)
        _repeat_interleave_kernel[(N * R,)](
            x, out,
            R, D1, D2, D3,
            BLOCK=BLOCK,
        )
        return out
