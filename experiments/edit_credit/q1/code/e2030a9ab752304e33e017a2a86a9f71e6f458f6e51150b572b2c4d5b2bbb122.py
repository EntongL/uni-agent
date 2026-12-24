import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_dim0_kernel(
    x_ptr,
    out_ptr,
    n,
    m,
    repeats,
):
    col = tl.program_id(0)
    acc = tl.zeros([1], dtype=tl.float32)
    for k in range(repeats):
        row = (col - k * n) % n
        val = tl.load(x_ptr + row * m + col)
        acc += val
    tl.store(out_ptr + col, tl.sum(acc))


@triton.jit
def _nansum_dim1_kernel(
    x_ptr,
    out_ptr,
    m,
    repeats,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < m
    vals = tl.load(x_ptr + row * m + offs, mask=mask, other=0.0)
    acc = tl.sum(vals) * repeats
    tl.store(out_ptr + row, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = torch.nan_to_num(x)
        x = x.contiguous()
        n, m = x.shape[0], x.shape[1]
        out = torch.empty((m,), dtype=x.dtype, device=x.device)

        if self.dim == 0:
            _nansum_dim0_kernel[(m,)](
                x,
                out,
                n,
                m,
                self.repeats,
            )
        else:
            _nansum_dim1_kernel[(n,)](
                x,
                out,
                m,
                self.repeats,
                BLOCK_M=triton.next_power_of_2(m),
            )
        return out
