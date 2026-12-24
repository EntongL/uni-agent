import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w1_ptr, w2_ptr, out_ptr, n_elements, num_params, block_size: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    for off in range(pid * block_size, n_elements, total * block_size):
        idx = off + tl.arange(0, block_size)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        channel = idx % num_params
        w1 = tl.load(w1_ptr + channel, mask=mask, other=0.0)
        w2 = tl.load(w2_ptr + channel, mask=mask, other=0.0)
        y = tl.where(x > 0, x, x * w1)
        y = tl.where(y > 0, y, y * w2)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 128
        grid = (1,)
        _prelu_kernel[grid](
            x, self.prelu1.weight, self.prelu2.weight, out,
            n_elements, self.num_parameters, block_size=block_size,
        )
        return out
