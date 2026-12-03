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
    max_val = -float('inf')
    for blk in range(tl.cdiv(N, BLOCK)):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-float('inf')).to(tl.float32)
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    # Second pass: compute softmax
    sum_exp = 0.0
    for blk in range(tl.cdiv(N, BLOCK)):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-float('inf')).to(tl.float32)
        exp_x = tl.exp(x - max_val)
        sum_exp += tl.sum(exp_x, axis=0)

    # Third pass: store result
    for blk in range(tl.cdiv(N, BLOCK)):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-float('inf')).to(tl.float32)
        exp_x = tl.exp(x - max_val)
        y = (exp_x / sum_exp).to(tl.float16)
        tl.store(y_row + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is contiguous FP16 of shape (1, 8192)
        assert x.is_contiguous()
        assert x.dtype == torch.float16
        assert x.dim() == 2
        assert x.shape[0] == 1

        m, n = x.shape
        y = torch.empty_like(x)

        BLOCK = 1024
        grid = (m,)
        softmax_kernel[grid](x, y, n, BLOCK=BLOCK)

        return y