import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(
    x_ptr, out_ptr,
    shift, dim,
    n0, n1, n2,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    total = n0 * n1 * n2
    mask = idx < total

    i2 = idx % n2
    tmp = idx // n2
    i1 = tmp % n1
    i0 = tmp // n1

    # torch.roll(x, shifts=shift, dims=dim): out[i] = x[(i - shift) % n]
    # Compute (i - shift) % n with guaranteed non-negative result by adding
    # n first (n is positive), avoiding any negative-modulo semantics.
    if dim == 0:
        s0 = (i0 - shift + n0) % n0
        s1 = i1
        s2 = i2
    elif dim == 1:
        s0 = i0
        s1 = (i1 - shift + n1) % n1
        s2 = i2
    else:
        s0 = i0
        s1 = i1
        s2 = (i2 - shift + n2) % n2

    src = (s0 * n1 + s1) * n2 + s2
    val = tl.load(x_ptr + src, mask=mask, other=0.0)
    tl.store(out_ptr + idx, val * val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        if x.dim() == 1:
            n0, n1, n2 = x.shape[0], 1, 1
        elif x.dim() == 2:
            n0, n1, n2 = x.shape[0], x.shape[1], 1
        else:
            n0, n1, n2 = x.shape[0], x.shape[1], x.shape[2]
        total = x.numel()
        BLOCK = 128
        grid = ((total + BLOCK - 1) // BLOCK,)
        _roll_pow_kernel[grid](
            x, out,
            self.shift, self.dim,
            n0, n1, n2,
            BLOCK=BLOCK,
        )
        return out
