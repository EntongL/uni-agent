import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, OUT,
    N,          # x.shape[1] (number of channels in x)
    D1,         # number of channels contributed by tensor1
    D2,         # number of channels contributed by tensor2
    H, W,       # spatial dims (x.shape[2], x.shape[3])
    divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nb = tl.cdiv(N * H * W, BLOCK)
    n1 = tl.cdiv(D1 * H * W, BLOCK)
    n2 = tl.cdiv(D2 * H * W, BLOCK)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)

    if base < N * H * W:
        # region 1: scaled x
        HW = H * W
        c = (base + tl.arange(0, BLOCK)) // HW
        s = (base + tl.arange(0, BLOCK)) % HW
        xv = tl.load(X + offs)
        tl.store(OUT + offs, xv / divisor)
    elif base < (N + D1) * H * W:
        # region 2: tensor1 expanded over (D1, H, W)
        HW = H * W
        idx = offs - N * H * W
        c = idx // HW
        s = idx % HW
        v = tl.load(T1 + c)  # broadcast over spatial dims
        tl.store(OUT + offs, v)
    elif base < (N + D1 + D2) * H * W:
        # region 3: tensor2 expanded over (D2, H, W)
        HW = H * W
        idx = offs - (N + D1) * H * W
        c = idx // HW
        s = idx % HW
        v = tl.load(T2 + c)  # broadcast over spatial dims
        tl.store(OUT + offs, v)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, N, H, W = x.shape
        d1 = self.tensor1.shape[0]
        d2 = self.tensor2.shape[0]
        total = (N + d1 + d2) * H * W
        out = torch.empty((B, N + d1 + d2, H, W), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            N, d1, d2, H, W,
            self.divisor,
            BLOCK=BLOCK,
        )
        return out
