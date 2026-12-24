import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W, P, C, HW, BLOCK_SIZE: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    h = pid_h * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = h < HW
    offs = (pid_b * C + pid_c) * HW + h
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + pid_c)
    p = tl.where(x > 0, x, x * w)
    tl.store(P + offs, p, mask=mask)


@triton.jit
def _normalize_kernel(P, Y, C, HW, BC: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_c = tl.arange(0, BC)
    h = pid_h * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_h = h < HW
    mask2 = mask_h[:, None] & (offs_c[None, :] < C)
    offs = (pid_b * C + offs_c[None, :]) * HW + h[:, None]
    p = tl.load(P + offs, mask=mask2, other=0.0)
    norm = tl.sqrt(tl.sum(p * p, axis=0) + 1e-12)
    y = p / norm[None, :]
    tl.store(Y + offs, y, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = 64
        BC = 128
        num_hw_blocks = triton.cdiv(HW, BLOCK_SIZE)

        P = torch.empty_like(x)
        Y = torch.empty_like(x)

        # PReLU pass: one program per (c, b, hw-block)
        _prelu_kernel[(C, B, num_hw_blocks)](
            x, self.prelu.weight, P, C, HW, BLOCK_SIZE=BLOCK_SIZE
        )

        # Normalize pass: one program per (b, hw-block), tiles over channels
        _normalize_kernel[(B, num_hw_blocks)](
            P, Y, C, HW, BC=BC, BLOCK_SIZE=BLOCK_SIZE
        )
        return Y
