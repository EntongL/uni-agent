import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(X, Y,
                       N, C, H, W, OH, OW,
                       BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # X: (N, C, H, W) contiguous, Y: (N, C, OH, OW)
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    # input row/col indices for this 2x2 block
    ih = pid_oh * 2
    iw = pid_ow * 2

    # offsets for the 2x2 window
    dh = tl.arange(0, 2)
    dw = tl.arange(0, 2)

    base = X + (pid_n * C + pid_c) * H * W

    # load 2x2 tile
    v00 = tl.load(base + ih * W + iw)
    v01 = tl.load(base + ih * W + (iw + 1))
    v10 = tl.load(base + (ih + 1) * W + iw)
    v11 = tl.load(base + (ih + 1) * W + (iw + 1))

    m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

    y_off = ((pid_n * C + pid_c) * OH + pid_oh) * OW + pid_ow
    tl.store(Y + y_off, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        grid = (N, C, OH, OW)
        _maxpool2d_kernel[grid](x, y, N, C, H, W, OH, OW,
                                BLOCK_H=2, BLOCK_W=2)
        return y
