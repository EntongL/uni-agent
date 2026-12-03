import torch
import triton
import triton.language as tl


@triton.jit
def row_center_kernel(
    x_ptr, y_ptr, N, num_blocks, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    x_row = x_ptr + row * N
    y_row = y_ptr + row * N

    # First pass: compute sum
    acc = 0.0
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(x, axis=0)

    mean = acc / N

    # Second pass: subtract mean and store
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean).to(tl.float16)
        tl.store(y_row + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == torch.float16, "Input must be FP16"
        assert x.is_contiguous(), "Input must be contiguous"
        m, n = x.shape
        y = torch.empty_like(x)

        BLOCK = 1024
        num_blocks = triton.cdiv(n, BLOCK)
        grid = (m,)

        row_center_kernel[grid](
            x, y, n, num_blocks, BLOCK=BLOCK
        )

        return y