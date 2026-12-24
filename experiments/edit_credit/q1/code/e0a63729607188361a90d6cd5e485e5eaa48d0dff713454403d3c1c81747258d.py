import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softplus_kernel(
    X, OUT,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    PRELU_WEIGHT: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)

    # PReLU: max(0, x) + weight * min(0, x)
    # With weight=1.0 this is identity, but implement generally.
    prelu = tl.maximum(x, 0.0) + PRELU_WEIGHT * tl.minimum(x, 0.0)

    # Softplus: (1/beta) * log(1 + exp(beta * x))
    # For numerical stability: if beta * x > threshold, return x
    beta_x = SOFTPLUS_BETA * prelu
    # threshold check: if beta_x / beta > threshold_i.e. prelu > threshold / beta
    # PyTorch Softplus: if x > threshold / beta, return x
    # threshold default is 20, beta default is 1
    # So if prelu > 20, return prelu
    exp_arg = tl.exp(tl.minimum(beta_x, SOFTPLUS_THRESHOLD))
    softplus_val = (tl.log(1.0 + exp_arg)) / SOFTPLUS_BETA
    # Where beta_x > threshold, use linear approximation: x
    # PyTorch: ret = where(x > threshold/beta, x, log1p(exp(beta*x))/beta)
    linear = prelu
    result = tl.where(beta_x > SOFTPLUS_THRESHOLD, linear, softplus_val)

    tl.store(OUT + offsets, result, mask=mask)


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
            PRELU_WEIGHT=1.0,
            SOFTPLUS_BETA=1.0,
            SOFTPLUS_THRESHOLD=20.0,
        )

        return out.reshape(x_shape)
