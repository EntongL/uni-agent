import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    mid,              # size of second dim
    sum_size,         # size of summed dim (last dim)
    BLOCK_MID: tl.constexpr,
    BLOCK_SUM: tl.constexpr,
):
    row = tl.program_id(0)
    # x shape: [outer, mid, sum_size]; sum over last dim -> [outer, mid]
    base = row * mid * sum_size
    offs_mid = tl.arange(0, BLOCK_MID)
    offs_sum = tl.arange(0, BLOCK_SUM)
    acc = tl.zeros((BLOCK_MID,), dtype=tl.float32)
    for i in range(0, sum_size, BLOCK_SUM):
        v = tl.load(x_ptr + base + offs_mid[:, None] * sum_size + (i + offs_sum)[None, :])
        acc += tl.sum(v, axis=1)
    # softmax over mid (dim=-1 of the [outer, mid] result)
    m = tl.max(acc)
    e = tl.exp(acc - m)
    denom = tl.sum(e)
    result = e / denom
    # tril on the [outer, mid] matrix: keep where col <= row
    result = tl.where(offs_mid <= row, result, 0.0)
    tl.store(out_ptr + row * mid + offs_mid, result)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        outer, mid, sum_size = x.shape
        out = torch.empty((outer, mid), dtype=x.dtype, device=x.device)
        BLOCK_MID = 32
        BLOCK_SUM = 64
        grid = (outer,)
        _sum_softmax_tril_kernel[grid](
            x, out,
            mid, sum_size,
            BLOCK_MID=BLOCK_MID,
            BLOCK_SUM=BLOCK_SUM,
        )
        return out
