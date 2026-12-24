import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(
    X,
    Out,
    M,
    N,
    diagonal,
    stride,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    # torch.roll(shifts=stride): out[col] = in[(col - stride) mod N]
    src = (cols - stride) % N
    x = tl.load(X + row * N + src, mask=mask, other=0.0)

    # Upper-triangular mask applied to the output position (post-roll)
    keep = cols >= diagonal
    out = tl.where(keep, x, 0.0)

    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        # Operate on the last dim as N; broadcast over leading dims as rows.
        N = shape[-1]
        M = x.numel() // N
        BLOCK = triton.next_power_of_2(N)
        grid = (M,)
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
