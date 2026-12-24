import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _xor_kernel(
    P, Other, Out,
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

    p = tl.load(P + offs, mask=mask, other=0).to(tl.int64)
    o = tl.load(Other + offs_other, mask=mask, other=0).to(tl.int64)
    xr = p ^ o
    out = xr.to(tl.float32)

    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, N, H, W = x.shape
        HW = H * W
        # torch.prod is not bitwise-reproducible in Triton float32; keep it as the
        # framework's exact reduction, then cast to int64 for the bitwise op.
        p = torch.prod(x, dim=1, keepdim=True).to(torch.int64)  # (B,1,N,HW)
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)

        BLOCK_N = 16
        BLOCK_HW = 32
        grid = (B, triton.cdiv(N, BLOCK_N), triton.cdiv(HW, BLOCK_HW))
        _xor_kernel[grid](
            p, self.other, out,
            N, HW,
            BLOCK_N=BLOCK_N, BLOCK_HW=BLOCK_HW,
        )
        return out
