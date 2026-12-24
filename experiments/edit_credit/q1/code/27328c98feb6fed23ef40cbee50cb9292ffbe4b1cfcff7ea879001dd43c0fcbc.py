import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(
    x_ptr,
    out_ptr,
    total,
    M,
    N,
    diagonal,
    shift,
    BLOCK: tl.constexpr,
):
    # x and out are contiguous tensors of shape (..., M, N).
    #   t = triu(x, diagonal): t[...][i][j] = x[...][i][j] if (j - i) >= diagonal else 0
    #   out = roll(t, shifts=shift, dims=-2) (the M axis):
    #       out[...][i][j] = t[...][(i - shift) mod M][j]
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    plane = M * N
    batch = offs // plane
    r = offs % plane
    i = r // N
    j = r % N

    src_row = (i - shift) % M
    src_off = batch * plane + src_row * N + j
    vals = tl.load(x_ptr + src_off, mask=mask, other=0.0)

    keep = (j - src_row) >= diagonal
    vals = tl.where(keep, vals, 0.0)

    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        M = x.shape[-2]
        total = x.numel()

        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _triu_roll_kernel[grid](
            x,
            out,
            total,
            M,
            N,
            self.diagonal,
            self.stride,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
