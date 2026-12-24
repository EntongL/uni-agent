import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, Out,
                        input_size, reduction_size, H, W,
                        BLOCK_C: tl.constexpr,
                        BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    nHW = H * W

    hw0 = (pid * BLOCK_HW) % nHW
    b0 = (pid * BLOCK_HW) // nHW

    c = tl.arange(0, BLOCK_C)
    hw = tl.arange(0, BLOCK_HW)
    hw = hw0 + hw
    hw = tl.where(hw < nHW, hw, 0)

    xb = b0 + hw // W
    yb = hw % W

    offs = xb[:, None, None] * input_size * H * W + \
        c[None, :, None] * H * W + yb[None, None, :]

    x = tl.load(X + offs)

    n = reduction_size.to(tl.float32)
    s1 = tl.sum(x, axis=1)
    mean = s1 / n
    xc = x - mean[:, None, None]
    s2 = tl.sum(xc * xc, axis=1)
    var = s2 / (n - 1.0)
    std = tl.sqrt(var)

    result = std[:, None, None] * (1.0 + x)
    tl.store(Out + offs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        nHW = H * W
        BLOCK_C = triton.next_power_of_2(max(1, C))
        BLOCK_HW = 32
        total = B * nHW
        grid = (triton.cdiv(total, BLOCK_HW),)

        _std_addcmul_kernel[grid](
            x, out,
            self.input_size, self.reduction_size, H, W,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
