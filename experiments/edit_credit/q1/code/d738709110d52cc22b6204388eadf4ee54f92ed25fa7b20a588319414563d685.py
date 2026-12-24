import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_log2_kernel(X, W, OUT,
                       n_elements,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)
    w = tl.load(W)  # scalar weight for num_parameters=1

    # PReLU: x if x > 0 else w * x
    prelu = tl.where(x > 0, x, w * x)
    # log2
    res = tl.log2(prelu)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters: int = 1):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _prelu_log2_kernel[grid](
            x_flat, self.prelu.weight, out,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x_shape)
