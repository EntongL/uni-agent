import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(x_ptr, out_ptr, diagonal, stride,
                      C, W,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # flat = b * C * W + c * W + col  ->  b, c, col
    col = pid % W
    bc = pid // W          # = b * C + c
    c = bc % C
    b = bc // C

    src = (col - stride) % W
    mask = src >= diagonal
    base = b * C * W + c * W
    val = tl.load(x_ptr + base + src, mask=mask, other=0.0)
    tl.store(out_ptr + base + col, val)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        C, W = x.shape[-2], x.shape[-1]
        grid = (x.numel(),)
        _triu_roll_kernel[grid](
            x, out, self.diagonal, self.stride, C, W, BLOCK=1,
        )
        return out
