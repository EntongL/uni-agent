import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(X, OUT,
                      C, H, W, OH, OW,
                      BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_nc = tl.program_id(2)
    pid_n = pid_nc // C
    pid_c = pid_nc % C

    base = X + (pid_n * C + pid_c) * H * W

    offs_h = pid_h * 2 + tl.arange(0, BLOCK_H)
    offs_w = pid_w * 2 + tl.arange(0, BLOCK_W)

    # gather the 2x2 window
    m00 = tl.load(base + offs_h * W + offs_w, mask=(offs_w < W)[None, :], other=float('-inf'))
    m01 = tl.load(base + offs_h * W + (offs_w + 1), mask=(offs_w + 1 < W)[None, :], other=float('-inf'))
    m10 = tl.load(base + (offs_h + 1) * W + offs_w, mask=(offs_w < W)[None, :], other=float('-inf'))
    m11 = tl.load(base + (offs_h + 1) * W + (offs_w + 1), mask=(offs_w + 1 < W)[None, :], other=float('-inf'))

    val = tl.maximum(tl.maximum(m00, m01), tl.maximum(m10, m11))

    out_base = OUT + (pid_n * C + pid_c) * OH * OW
    tl.store(out_base + offs_h * OW + offs_w, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_H = triton.next_power_of_2(max(1, OH))
        BLOCK_W = triton.next_power_of_2(max(1, OW))

        grid = (1, 1, N * C)
        _maxpool2d_kernel[grid](x, out, C, H, W, OH, OW,
                                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
