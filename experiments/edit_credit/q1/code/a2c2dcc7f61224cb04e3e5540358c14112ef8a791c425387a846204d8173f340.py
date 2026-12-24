import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_softplus_kernel(X, W, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)
    w = tl.load(W)

    # PReLU: max(0, x) + w * min(0, x)
    prelu_x = tl.maximum(0.0, x) + w * tl.minimum(0.0, x)

    # Softplus: log(1 + exp(x)), with threshold=20 for numerical stability
    # For x > threshold: softplus(x) ≈ x
    # For x <= threshold: softplus(x) = log(1 + exp(x))
    threshold = 20.0
    softplus_x = tl.where(prelu_x > threshold, prelu_x, tl.log(1.0 + tl.exp(prelu_x)))

    tl.store(OUT + offsets, softplus_x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.prelu = nn.PReLU()
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.contiguous().view(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        w_param = self.prelu.weight

        _prelu_softplus_kernel[grid](x_flat, w_param, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(x_shape)
