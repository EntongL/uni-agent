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

    # Find max
    max_val = -float('inf')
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


def launch_softmax(x, y, block: int) -> None:
    m, n = x.shape
    num_blocks = triton.cdiv(n, block)
    softmax_kernel[(m,)](
        x, y, n,
        x.stride(0), y.stride(0),
        num_blocks, BLOCK=block,
    )


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = 1024

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        launch_softmax(x, y, self.block)
        return y