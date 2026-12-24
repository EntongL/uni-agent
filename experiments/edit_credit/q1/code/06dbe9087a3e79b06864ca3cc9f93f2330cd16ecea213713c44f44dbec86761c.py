import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(
    x_ptr, out_ptr,
    ndim, n0, n1, n2, n3,
    shift, dim,
    BLOCK: tl.constexpr,
):
    # linear element index
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if ndim == 4:
        total = n0 * n1 * n2 * n3
    else:
        total = n0 * n1 * n2
    mask = idx < total

    if ndim == 4:
        k = idx % n3
        j = (idx // n3) % n2
        i = (idx // (n2 * n3)) % n1
        w = idx // (n1 * n2 * n3)
    else:
        k = idx % n2
        j = (idx // n2) % n1
        i = idx // (n1 * n2)
        w = 0

    # roll along `dim` by `shift`: out[d] index d gets x[(d - shift) % n_d]
    # Select the rolled coordinate for each axis without runtime branching.
    sw = (w - shift) % n0
    si = (i - shift) % n1
    sj = (j - shift) % n2
    sk = (k - shift) % n3

    src_w = tl.where(dim == 0, sw, w)
    src_i = tl.where(dim == 1, si, i)
    src_j = tl.where(dim == 2, sj, j)
    src_k = tl.where(dim == 3, sk, k)

    if ndim == 4:
        src_idx = ((src_w * n1 + src_i) * n2 + src_j) * n3 + src_k
    else:
        src_idx = (src_i * n2 + src_j) * n3 + src_k

    val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    res = val * val
    tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        x = x.data
        # zeros_like so any lanes the kernel does not write (tail of the
        # last block, or the empty buffer when numel < BLOCK) are zero rather
        # than uninitialized memory.
        out = torch.zeros_like(x)
        shape = x.shape
        ndim = len(shape)
        s = list(shape) + [1, 1, 1, 1]
        n0, n1, n2, n3 = s[0], s[1], s[2], s[3]
        total = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _roll_pow_kernel[grid](
            x, out, ndim, n0, n1, n2, n3, self.shift, self.dim,
            BLOCK=BLOCK,
        )
        return out
