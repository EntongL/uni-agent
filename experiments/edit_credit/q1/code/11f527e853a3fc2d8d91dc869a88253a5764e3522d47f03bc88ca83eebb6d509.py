import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, Out,
                        input_size, reduction_size, H, W, B,
                        BLOCK_C: tl.constexpr,
                        BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    nHW = H * W

    c0 = (pid * BLOCK_C) % nHW
    b0 = (pid * BLOCK_C) // nHW

    c = tl.arange(0, BLOCK_C) + c0            # contiguous H*W (axis 1)
    hwt = tl.arange(0, BLOCK_HW)              # channel position (axis 0)
    b = b0 + hwt // input_size
    ch = hwt % input_size

    row = ch[:, None] * H * W
    col = c[None, :] * input_size * H * W
    base = row + col

    n = reduction_size.to(tl.float32)

    offs = b[:, None] * input_size * H * W + base
    x = tl.load(X + offs)                     # [BLOCK_HW, BLOCK_C]

    s1 = tl.sum(x, axis=1)                    # reduce over H*W -> [BLOCK_HW]
    mean = s1 / n
    xc = x - mean[:, None]
    s2 = tl.sum(xc * xc, axis=1)
    var = s2 / (n - 1.0)
    std = tl.sqrt(var)

    result = std[:, None] * (1.0 + x)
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
        BLOCK_C = 32
        BLOCK_HW = triton.next_power_of_2(max(1, C))
        total = B * nHW
        grid = (triton.cdiv(total, BLOCK_C),)

        _std_addcmul_kernel[grid](
            x, out,
            self.input_size, self.reduction_size, H, W, B,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
