import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(
    X, Other, Out,
    N, HW,
    BLOCK_N: tl.constexpr, BLOCK_HW: tl.constexpr,
):
    b = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_hw = tl.program_id(2)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    offs = b * N * HW + n[:, None] * HW + hw[None, :]
    offs_other = n[:, None] * HW + hw[None, :]
    mask = (n[:, None] < N) & (hw[None, :] < HW)

    x0 = tl.load(X + offs, mask=mask, other=0.0)
    x1 = tl.load(X + (N * HW) + offs, mask=mask, other=0.0)
    x2 = tl.load(X + (2 * N * HW) + offs, mask=mask, other=0.0)

    # torch.prod over dim=1 (N=3) reduces left-to-right: (x0 * x1) * x2
    prod = (x0 * x1) * x2

    o = tl.load(Other + offs_other, mask=mask, other=0.0).to(tl.int64)
    p = prod.to(tl.int64)
    out = (p ^ o).to(tl.float32)

    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, N, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)

        BLOCK_N = 16
        BLOCK_HW = 32
        grid = (B, triton.cdiv(N, BLOCK_N), triton.cdiv(HW, BLOCK_HW))
        _prod_xor_kernel[grid](
            x, self.other, out,
            N, HW,
            BLOCK_N=BLOCK_N, BLOCK_HW=BLOCK_HW,
        )
        return out
