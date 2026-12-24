import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad_kernel(X, Y, Out,
                        HW,  # 224*224
                        total,  # C * HW
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # offs is flat over (C, H, W) with C channels, each HW elements
    # x flat index == offs (x shape (1, C, H, W) contiguous -> (C,H,W))
    # y broadcasts over C: y flat index = h*W + w = offs % HW
    x = tl.load(X + offs, mask=mask)
    y_idx = offs % HW
    y = tl.load(Y + y_idx, mask=mask)

    prod = x * y
    # deg2rad: * pi / 180
    res = prod * (3.141592653589793 / 180.0)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        # x shape (1, C, H, W), y shape (1, 1, H, W)
        shape = x.shape
        # reduce leading 1 dim
        C = shape[1]
        H = shape[2]
        W = shape[3]
        HW = H * W
        total = C * HW

        out = torch.empty_like(x)
        out_flat = out.view(-1)
        x_flat = x.view(-1)
        y_flat = y.view(-1)  # shape (1,1,H,W) -> HW elements

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mul_deg2rad_kernel[grid](x_flat, y_flat, out_flat,
                                  HW, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
