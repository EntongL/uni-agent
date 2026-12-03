import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    x_ptr, y_ptr, N,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * N
    y_row = y_ptr + row * N

    # First pass: find max and compute sum of exp(x - max)
    max_val = tl.full((1,), float('-inf'), dtype=tl.float32)
    sum_exp = tl.zeros((1,), dtype=tl.float32)

    num_blocks = tl.cdiv(N, BLOCK)

    # Find max
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=float('-inf')).to(tl.float32)
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    # Compute sum of exp(x - max)
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=float('-inf')).to(tl.float32)
        exp_val = tl.exp(x - max_val)
        sum_exp += tl.sum(exp_val, axis=0)

    # Second pass: compute softmax and store
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=float('-inf')).to(tl.float32)
        exp_val = tl.exp(x - max_val)
        softmax_val = exp_val / sum_exp
        tl.store(y_row + offs, softmax_val.to(tl.float16), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous(), "Input must be contiguous"
        assert x.dtype == torch.float16, "Input must be FP16"
        assert x.dim() == 2, "Input must be 2D"

        m, n = x.shape
        y = torch.empty_like(x)

        BLOCK = 1024
        grid = (m,)

        softmax_kernel[grid](
            x, y, n,
            BLOCK=BLOCK,
        )

        return y