import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_square_kernel(
    X_ptr,
    Y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)
    sq = x * x
    # SiLU(sq) = sq * sigmoid(sq) = sq / (1 + exp(-sq))
    sq_f32 = sq.to(tl.float32)
    neg_sq = -sq_f32
    exp_neg_sq = tl.exp(neg_sq)
    sig = 1.0 / (1.0 + exp_neg_sq)
    result = sq_f32 * sig
    result = result.to(Y_ptr.dtype.element_ty)

    tl.store(Y_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_contig = x.contiguous()
        x_flat = x_contig.view(-1)
        n_elements = x_flat.numel()

        y = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _silu_square_kernel[grid](
            x_flat,
            y,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return y.view(orig_shape)
