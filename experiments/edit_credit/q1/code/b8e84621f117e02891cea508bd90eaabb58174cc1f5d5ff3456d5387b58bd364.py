import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(X, A, OUT,
                      M, C, HW,
                      BLOCK_M: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    m_mask = offs_m < M
    hw_mask = offs_hw < HW
    x_mask = m_mask[:, None] & hw_mask[None, :]

    acc = tl.full((BLOCK_M, BLOCK_HW), float("-inf"), dtype=tl.float32)

    for c in tl.range(0, C):
        x_ptrs = X + offs_m[:, None] * (C * HW) + c * HW + offs_hw[None, :]
        x = tl.load(x_ptrs, mask=x_mask, other=float("-inf"))
        a = tl.load(A + c)
        a = a.to(x.dtype)
        pos = tl.maximum(x, tl.zeros_like(x))
        neg = tl.minimum(x, tl.zeros_like(x))
        y = pos + a * neg
        acc = tl.maximum(acc, y.to(tl.float32))

    out_ptrs = OUT + offs_m[:, None] * HW + offs_hw[None, :]
    tl.store(out_ptrs, acc, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        x = x.contiguous()
        M, C, H, W = x.shape
        HW = H * W
        out = torch.empty((M, H, W), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_HW = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(HW, BLOCK_HW))
        _prelu_max_kernel[grid](
            x, self.prelu.weight, out,
            M, C, HW,
            BLOCK_M=BLOCK_M, BLOCK_HW=BLOCK_HW,
        )
        return out
