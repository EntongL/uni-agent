import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, Out, HW,
                        BLOCK_HW: tl.constexpr,
                        BLOCK_C: tl.constexpr):
    hw0 = tl.program_id(0) * BLOCK_HW
    hw = tl.arange(0, BLOCK_HW) + hw0            # contiguous HW (axis 0)
    c = tl.arange(0, BLOCK_C)                     # channel (axis 1)
    b = hw // HW
    hw_in = hw % HW

    offs = (b[:, None] * BLOCK_C + c[None, :]) * HW + hw_in[:, None]
    x = tl.load(X + offs)                          # [BLOCK_HW, BLOCK_C]
    x = x.to(tl.float32)

    n = HW.to(tl.float32)                          # reduction over HW (runtime scalar)
    s1 = tl.sum(x, axis=1)                         # reduce over HW -> [BLOCK_C]
    mean = s1 / n
    # two-pass (x-mean)^2: exact unbiased variance over HW
    var = tl.sum((x - mean[None, :]) * (x - mean[None, :]), axis=1) / (n - 1.0)
    std = tl.sqrt(var)                             # [BLOCK_C]

    result = std[None, :] * (1.0 + x)
    tl.store(Out + offs, result.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        HW = H * W
        BLOCK_HW = 1
        BLOCK_C = triton.next_power_of_2(max(1, C))
        grid = (B * HW,)

        _std_addcmul_kernel[grid](
            x, out, HW,
            BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C,
        )
        return out
