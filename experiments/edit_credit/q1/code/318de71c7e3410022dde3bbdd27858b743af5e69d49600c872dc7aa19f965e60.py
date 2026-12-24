import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    dim_size,          # size of summed dim (num_dims)
    last_dim,          # size of last dim
    batch,             # size of first dim (rows)
    BLOCK_LAST: tl.constexpr,
):
    row = tl.program_id(0)
    # x shape: [batch, dim_size, last_dim]
    # sum over dim=dim_size (middle), producing [batch, last_dim]
    # offset for this row in the summed dim
    base = row * dim_size * last_dim
    acc = tl.zeros((BLOCK_LAST,), dtype=tl.float32)
    for i in range(0, dim_size):
        offs = tl.arange(0, BLOCK_LAST)
        v = tl.load(x_ptr + base + i * last_dim + offs)
        acc += v
    # softmax over last dim
    m = tl.max(acc)
    e = tl.exp(acc - m)
    denom = tl.sum(e)
    result = e / denom
    # tril: keep where col <= row
    offs = tl.arange(0, BLOCK_LAST)
    result = tl.where(offs <= row, result, 0.0)
    tl.store(out_ptr + row * last_dim + offs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        batch, dim_size, last_dim = x.shape
        out = torch.empty((batch, last_dim), dtype=x.dtype, device=x.device)
        BLOCK_LAST = 64
        grid = (batch,)
        _sum_softmax_tril_kernel[grid](
            x, out,
            dim_size,
            last_dim,
            batch,
            BLOCK_LAST=BLOCK_LAST,
        )
        return out
