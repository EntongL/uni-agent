import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(
    x_ptr, out_ptr,
    n0, n1, n2,
    shift, dim,
    BLOCK: tl.constexpr,
):
    # linear element index
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = n0 * n1 * n2
    mask = idx < total
    # decompose into (i, j, k)
    k = idx % n2
    j = (idx // n2) % n1
    i = idx // (n1 * n2)

    if dim == 0:
        src_i = (i - shift) % n0
        src_j = j
        src_k = k
    elif dim == 1:
        src_i = i
        src_j = (j - shift) % n1
        src_k = k
    else:
        src_i = i
        src_j = j
        src_k = (k - shift) % n2

    src_idx = (src_i * n1 + src_j) * n2 + src_k
    val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    res = val * val
    tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        n0, n1, n2 = x.shape
        BLOCK = 128
        total = n0 * n1 * n2
        grid = (triton.cdiv(total, BLOCK),)
        _roll_pow_kernel[grid](
            x, out, n0, n1, n2, self.shift, self.dim,
            BLOCK=BLOCK,
        )
        return out
