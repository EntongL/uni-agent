import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, Out,
                        input_size, reduction_size, H, W, B,
                        BLOCK_C: tl.constexpr,
                        BLOCK_HW: tl.constexpr):
    hw0 = tl.program_id(0) * BLOCK_HW
    hw = tl.arange(0, BLOCK_HW)
    yb = (hw0 + hw) % W
    hw_stride = W * input_size * H

    c = tl.arange(0, BLOCK_C)

    n = reduction_size.to(tl.float32)

    for b in range(B):
        xb = b * input_size * H * W
        offs = c[:, None] * H * W + xb + yb[None, :] * hw_stride
        x = tl.load(X + offs)

        s1 = tl.sum(x, axis=0)
        mean = s1 / n
        xc = x - mean[None, :]
        s2 = tl.sum(xc * xc, axis=0)
        var = s2 / (n - 1.0)
        std = tl.sqrt(var)

        result = std[None, :] * (1.0 + x)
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
        grid = (triton.cdiv(nHW, BLOCK_HW),)

        _std_addcmul_kernel[grid](
            x, out,
            self.input_size, self.reduction_size, H, W, B,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
