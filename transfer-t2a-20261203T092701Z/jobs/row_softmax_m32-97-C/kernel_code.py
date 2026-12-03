import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    x_ptr, y_ptr, N,
    stride_xm, stride_ym,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_xm
    y_row = y_ptr + row * stride_ym

    # Find max
    max_val = -float('inf')
    num_blocks = tl.cdiv(N, BLOCK)
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-float('inf')).to(tl.float32)
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    # Compute exp and sum
    exp_sum = 0.0
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-float('inf')).to(tl.float32)
        e = tl.exp(x - max_val)
        exp_sum += tl.sum(e, axis=0)

    # Normalize and store
    inv_sum = 1.0 / exp_sum
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-float('inf')).to(tl.float32)
        e = tl.exp(x - max_val) * inv_sum
        tl.store(y_row + offs, e.to(tl.float16), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        y = torch.empty_like(x)
        BLOCK = 1024
        grid = (m,)
        softmax_kernel[grid](
            x, y, n,
            x.stride(0), y.stride(0),
            BLOCK=BLOCK,
        )
        return y