import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_prelu_kernel(X, W, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    w = tl.load(W)
    log_x = tl.log(x)
    # PReLU: out = log_x if log_x > 0 else w * log_x
    result = tl.where(log_x > 0, log_x, w * log_x)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        x_4d = x.contiguous()
        out = torch.empty_like(x_4d)
        n_elements = x_4d.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log_prelu_kernel[grid](x_4d, self.prelu.weight, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
