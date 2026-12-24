import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, out_ptr, w1_ptr, w2_ptr, num_channels, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles a block of elements
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # channel index for each element (channels along dim 1)
    ch = (offs // (n_elements // num_channels)) % num_channels
    w1 = tl.load(w1_ptr + ch, mask=mask, other=0.0)
    y1 = tl.where(x > 0, x, w1 * x)
    w2 = tl.load(w2_ptr + ch, mask=mask, other=0.0)
    y2 = tl.where(y1 > 0, y1, w2 * y1)
    tl.store(out_ptr + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)
        self.num_parameters = num_parameters

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        num_channels = self.num_parameters
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_kernel[grid](
            x, out,
            self.prelu1.weight, self.prelu2.weight,
            num_channels, n_elements,
            BLOCK=BLOCK,
        )
        return out
