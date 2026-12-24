import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    B, C, H, W,
    ph, pw,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (C * H * W)
    rem = pid % (C * H * W)
    c = rem // (H * W)
    hw = rem % (H * W)
    h = hw // W
    w = hw % W

    # padded tensor dims
    Hp = H + 2 * ph
    Wp = W + 2 * pw
    op = b * Hp * Wp * C + c * Hp * Wp + h * Wp + w

    x_val = tl.load(x_ptr + b * C * H * W + c * H * W + hw)
    w_val = tl.load(w_ptr + op)
    res = x_val + w_val * x_val
    tl.store(out_ptr + op, res)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        pw = self.pad_width
        ph = self.pad_height
        Hp = H + 2 * ph
        Wp = W + 2 * pw

        out = torch.empty((B, C, Hp, Wp), dtype=x.dtype, device=x.device)
        out.fill_(self.value)

        numel = B * C * H * W
        _pad_addcmul_kernel[(numel,)](
            x, self.weight, out,
            B, C, H, W, ph, pw,
            BLOCK=1,
        )
        return out
