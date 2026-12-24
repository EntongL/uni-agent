import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(
    X,
    Out,
    N,
    diagonal,
    stride,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    # torch.roll(shifts=stride): out[col] = in[(col - stride) mod N].
    # Compute the wrapped source index without a modulo op.
    src = cols - stride
    src = tl.where(src < 0, src + N, src)

    x = tl.load(X + row * N + src, mask=mask, other=0.0)

    # Reference order: x = triu(x, diagonal) then roll. The upper-triangular
    # mask applies to the source (pre-roll) index, i.e. keep where src >= diagonal.
    keep = (src >= diagonal).to(tl.float32)
    out = x * keep

    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        N = shape[-1]
        M = x.numel() // N
        BLOCK = triton.next_power_of_2(N)
        grid = (M,)
        _triu_roll_kernel[grid](
            x,
            out,
            N,
            self.diagonal,
            self.stride,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
