import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    diagonal,
    shift,
    BLOCK: tl.constexpr,
):
    # x and out are contiguous 3D tensors of shape (B, M, N).
    #   t = triu(x, diagonal): t[b][i][k] = x[b][i][k] if (k - i) >= diagonal else 0
    #   out = roll(t, shifts=shift, dims=1): out[b][i][j] = t[b][i][(j - shift) mod N]
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = M * N
    mask = offs < total

    b = offs // total
    r = offs % total
    i = r // N
    j = r % N

    src = (j - shift) % N
    src_off = b * total + i * N + src
    vals = tl.load(x_ptr + src_off, mask=mask, other=0.0)

    keep = (src - i) >= diagonal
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
            M,
            N,
            self.diagonal,
            self.stride,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
