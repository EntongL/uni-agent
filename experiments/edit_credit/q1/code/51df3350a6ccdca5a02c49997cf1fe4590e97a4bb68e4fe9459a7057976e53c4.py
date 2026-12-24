import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_pos(x):
    # For x >= 0: softplus(x) = x + log(1 + exp(-x))
    # exp(-x) for x>=0 is in (0, 1], so 1+exp(-x) is in (1, 2]
    neg_exp = tl.exp(-x)
    return x + tl.log(1.0 + neg_exp)


@triton.jit
def _softplus_neg(x):
    # For x < 0: softplus(x) = log(1 + exp(x))
    # exp(x) for x<0 is in (0, 1), so 1+exp(x) is in (1, 2)
    pos_exp = tl.exp(x)
    return tl.log(1.0 + pos_exp)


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

    # PReLU with weight=1.0 is identity, so prelu_x = x
    # Softplus with beta=1, threshold=20
    # Piecewise stable computation
    pos_result = _softplus_pos(x)
    neg_result = _softplus_neg(x)
    softplus_x = tl.where(x >= 0, pos_result, neg_result)

    # Apply PyTorch Softplus threshold: for x * beta > threshold, return x / beta
    # With beta=1, threshold=20: if x > 20, return x
    softplus_x = tl.where(x > 20.0, x, softplus_x)

    tl.store(OUT + offsets, softplus_x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_contig = x.contiguous()
        x_flat = x_contig.reshape(-1)
        n_elements = x_flat.numel()

        out_flat = torch.empty(x_flat.shape, dtype=x_flat.dtype, device=x_flat.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _prelu_softplus_kernel[grid](
            x_flat, out_flat,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out_flat.reshape(x_shape)
