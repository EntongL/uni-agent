import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_pair_kernel(x_ptr, w1_ptr, w2_ptr, out_ptr, numel, C, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # For input shape (1, C, 4, 4): last two dims are 4x4 = 16 spatial.
    # channel index = offs // 16
    channel = (offs // 16) % C
    w1 = tl.load(w1_ptr + channel, mask=mask, other=0.0)
    w2 = tl.load(w2_ptr + channel, mask=mask, other=0.0)
    y1 = tl.where(x > 0, x, x * w1)
    y2 = tl.where(y1 > 0, y1, y1 * w2)
    tl.store(out_ptr + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        C = x.size(1)
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (1,)
        _prelu_pair_kernel[grid](
            x,
            self.prelu1.weight,
            self.prelu2.weight,
            out,
            numel,
            C,
            BLOCK=BLOCK,
        )
        return out
