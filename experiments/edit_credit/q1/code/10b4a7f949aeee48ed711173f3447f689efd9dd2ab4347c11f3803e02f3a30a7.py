import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softplus_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    PReLU_SLOPE: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    # PReLU: max(x, 0) + slope * min(x, 0)
    pos = tl.maximum(x, 0.0)
    neg = tl.minimum(x, 0.0)
    prelu_out = pos + PReLU_SLOPE * neg

    # Softplus: log(1 + exp(y)) for y < threshold, else y
    sp = tl.where(prelu_out < SOFTPLUS_THRESHOLD,
                  tl.log(1.0 + tl.exp(prelu_out)),
                  prelu_out)

    tl.store(out_ptr + offsets, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.prelu_slope = 0.25  # nn.PReLU() default weight
        self.softplus_threshold = 20.0  # nn.Softplus() default threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _prelu_softplus_kernel[grid](
            x, out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
            PReLU_SLOPE=self.prelu_slope,
            SOFTPLUS_THRESHOLD=self.softplus_threshold,
        )
        return out
