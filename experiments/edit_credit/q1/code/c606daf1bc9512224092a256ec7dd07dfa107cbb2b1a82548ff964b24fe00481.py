import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_flat_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + off + cols, mask=mask, other=0.0)
    result = tl.cumsum(tl.log(vals), axis=0)
    tl.store(out_ptr + off + cols, result, mask=mask)


@triton.jit
def _log_cumsum_row_kernel(x_ptr, out_ptr, row, cols, N, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    mask = idx < cols
    vals = tl.load(x_ptr + row * N + idx, mask=mask, other=0.0)
    result = tl.cumsum(tl.log(vals), axis=0)
    tl.store(out_ptr + row * N + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        dims = list(x.shape)
        if dims and dims[0] == 1:
            return torch.cumsum(torch.log(x), dim=0)
        if len(dims) == 2:
            rows, cols = dims
            if rows == 1:
                _log_cumsum_flat_kernel[(triton.cdiv(cols, 64),)](
                    x, out, cols, BLOCK=64)
            else:
                _log_cumsum_row_kernel[(rows,)](
                    x, out, rows, cols, cols, BLOCK=triton.next_power_of_2(cols))
        else:
            r0 = dims[0]
            tail = int(torch.prod(torch.tensor(dims[1:])).item())
            flat = x.reshape(r0, tail)
            _log_cumsum_row_kernel[(r0,)](
                flat, out.reshape(r0, tail), r0, tail, tail,
                BLOCK=triton.next_power_of_2(tail))
        return out
