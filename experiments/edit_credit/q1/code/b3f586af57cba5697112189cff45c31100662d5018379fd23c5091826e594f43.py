import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(X, Y,
                       N, C, H, W, OH, OW,
                       BLOCK: tl.constexpr):
    # X: (N, C, H, W) contiguous, Y: (N, C, OH, OW)
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = X + (pid_n * C + pid_c) * H * W
    ybase = Y + (pid_n * C + pid_c) * OH * OW

    nout = OH * OW
    for start in range(0, nout, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < nout

        oh = offs // OW
        ow = offs % OW
        ih = oh * 2
        iw = ow * 2

        v00 = tl.load(base + ih * W + iw, mask=mask)
        v01 = tl.load(base + ih * W + (iw + 1), mask=mask)
        v10 = tl.load(base + (ih + 1) * W + iw, mask=mask)
        v11 = tl.load(base + (ih + 1) * W + (iw + 1), mask=mask)

        m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

        tl.store(ybase + offs, m, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        nout = OH * OW
        BLOCK = 128
        grid = (N, C)
        _maxpool2d_kernel[grid](x, y, N, C, H, W, OH, OW, BLOCK=BLOCK)
        return y
