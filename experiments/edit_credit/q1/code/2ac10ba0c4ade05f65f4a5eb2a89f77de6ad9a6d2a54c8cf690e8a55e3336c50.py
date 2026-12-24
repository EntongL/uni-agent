import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(
    x_ptr,
    out_ptr,
    N,
    stride,
    diagonal,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x_mask = cols < N

    # torch.roll(shifts=stride, dims=1): out[row, j] = triu[row, (j - stride) mod N].
    # Compute the source column for each output column.
    src = cols - stride
    src = tl.where(src < 0, src + N, src)

    # Load the source row and apply the upper-triangular mask:
    # keep element when src - row >= diagonal (i.e. src >= row + diagonal).
    x_val = tl.load(x_ptr + row * N + src, mask=x_mask, other=0.0)
    keep = (src >= row + diagonal) & x_mask
    out_val = tl.where(keep, x_val, 0.0)

    # Store the output row: every column written exactly once.
    tl.store(out_ptr + row * N + cols, out_val, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        if x.dim() == 1:
            M, N = 1, shape[0]
        else:
            M = x.numel() // shape[-1]
            N = shape[-1]
        BLOCK = triton.next_power_of_2(N)
        _triu_roll_kernel[(M,)](
            x,
            out,
            N,
            self.stride,
            self.diagonal,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
