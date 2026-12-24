import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    max_val,
    shift_amount,
    BLOCK_SIZE: tl.constexpr,
):
    # 2D tensor of shape (M, N); roll along dim 1 with shift_amount.
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    src = (offs - shift_amount) % N
    val = tl.load(x_ptr + row * N + src, mask=mask)
    res = tl.maximum(val, max_val)
    tl.store(out_ptr + row * N + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M = x.shape[0]
        N = x.shape[1]
        BLOCK_SIZE = 16
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _maximum_roll_kernel[grid](
            x, out, M, N, self.max_val, self.shift_amount,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
