import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softplus_kernel(
    X_ptr, W_ptr, OUT_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)
    w = tl.load(W_ptr)

    # PReLU: max(0, x) + w * min(0, x)
    prelu_out = tl.maximum(0.0, x) + w * tl.minimum(0.0, x)

    # Softplus: ln(1 + exp(x)), with threshold for numerical stability
    # torch Softplus default: beta=1, threshold=20
    # For x > threshold, softplus(x) ~= x
    # For x <= threshold, softplus(x) = ln(1 + exp(x))
    sp = tl.where(prelu_out > 20.0, prelu_out, tl.log(1.0 + tl.exp(prelu_out)))

    tl.store(OUT_ptr + offsets, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.prelu_weight = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.contiguous().view(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _prelu_softplus_kernel[grid](
            x_flat, self.prelu_weight, out,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(x_shape)
