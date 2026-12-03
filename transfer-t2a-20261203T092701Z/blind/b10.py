import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    x_ptr, y_ptr, N,
    stride_xm, stride_ym,
    num_blocks, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_xm
    y_row = y_ptr + row * stride_ym

    # First pass: find max
    max_val = -float('inf')
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-float('inf')).to(tl.float32)
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    # Second pass: compute exp(x - max) and sum
    sum_val = 0.0
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-float('inf')).to(tl.float32)
        exp_x = tl.exp(x - max_val)
        sum_val += tl.sum(exp_x, axis=0)

    # Third pass: write normalized result
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-float('inf')).to(tl.float32)
        exp_x = tl.exp(x - max_val)
        y = (exp_x / sum_val).to(tl.float16)
        tl.store(y_row + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.BLOCK = 1024

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        y = torch.empty_like(x)
        num_blocks = triton.cdiv(n, self.BLOCK)
        softmax_kernel[(m,)](
            x, y, n,
            x.stride(0), y.stride(0),
            num_blocks, BLOCK=self.BLOCK,
        )
        return y