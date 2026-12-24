import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_fused_kernel(
    x_ptr, w1_ptr, w2_ptr, out_ptr, numel, C, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < numel
    x = tl.load(x_ptr + off, mask=mask)
    ch = (off % C).to(x.dtype)
    w1 = tl.load(w1_ptr + ch, mask=mask)
    y = tl.where(x >= 0, x, x * w1)
    w2 = tl.load(w2_ptr + ch, mask=mask)
    y2 = tl.where(y >= 0, y, y * w2)
    tl.store(out_ptr + off, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        numel = x.numel()
        c = self.prelu1.weight.shape[0]
        out = torch.empty_like(x)
        grid = ((numel + 127) // 128,)
        _prelu_fused_kernel[grid](
            x, self.prelu1.weight, self.prelu2.weight, out, numel, c, BLOCK=128
        )
        return out
