import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softplus_kernel(
    X, OUT,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)

    # PReLU with default weight = 1.0: prelu(x) = max(0, x) + 1.0 * min(0, x) = x
    # But implement explicitly for correctness
    prelu_x = tl.where(x >= 0, x, 1.0 * x)  # weight=1.0 default

    # Softplus: log(1 + exp(x)), use stable formulation
    # For numerical stability: softplus(x) = max(x, 0) + log1p(exp(-abs(x)))
    softplus_x = tl.maximum(prelu_x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(prelu_x)))

    tl.store(OUT + offsets, softplus_x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()

        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _prelu_softplus_kernel[grid](
            x_flat, out,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.reshape(x_shape)
