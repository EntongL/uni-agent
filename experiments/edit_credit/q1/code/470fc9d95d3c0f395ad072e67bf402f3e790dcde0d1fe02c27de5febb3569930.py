import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_kernel(x_ptr, out_ptr, cond,
                  B, H, W,
                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ob = pid % B
    oh = (pid // B) % H
    ow = pid // (B * H)

    row_start = (ob * H + oh) * W + ow * BLOCK
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row_start + offs)
    x = tl.where(x > cond, x, cond)
    tl.store(out_ptr + row_start + offs, x)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        cond = self.condition_tensor.item()
        BLOCK = 128
        grid = (B * H * W // BLOCK,)
        _where_kernel[grid](x, out, cond, B, H, W, BLOCK=BLOCK)
        return out
