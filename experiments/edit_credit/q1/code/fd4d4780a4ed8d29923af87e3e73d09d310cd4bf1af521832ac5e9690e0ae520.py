import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, Out,
                        input_size, reduction_size, H, W, B,
                        C: tl.constexpr,
                        BLOCK_HW: tl.constexpr):
    hw0 = tl.program_id(0) * BLOCK_HW
    hw = tl.arange(0, BLOCK_HW) + hw0          # contiguous along H*W (axis 0)
    c = tl.arange(0, C)                          # exact channel count (axis 1, no padding)

    row = hw[:, None] * input_size               # [BLOCK_HW, 1]
    col = c[None, :] * H * W                     # [1, C]
    base = row + col

    n = reduction_size.to(tl.float32)

    for b in range(B):
        offs = b * input_size * H * W + base
        x = tl.load(X + offs)                    # [BLOCK_HW, C], HW contiguous

        s1 = tl.sum(x, axis=1)                   # reduce over C -> [BLOCK_HW]
        mean = s1 / n
        xc = x - mean[:, None]
        s2 = tl.sum(xc * xc, axis=1)
        var = s2 / (n - 1.0)
        std = tl.sqrt(var)

        result = (1.0 + x) * std[:, None]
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
        BLOCK_HW = 32
        grid = (triton.cdiv(nHW, BLOCK_HW),)

        _std_addcmul_kernel[grid](
            x, out,
            self.input_size, self.reduction_size, H, W, B,
            C=C, BLOCK_HW=BLOCK_HW,
        )
        return out
