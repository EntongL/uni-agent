import torch
import triton
import triton.language as tl


@triton.jit
def _bitwise_xor_where_kernel(
    x_ptr, out_ptr, n_elements,
    x_xor_value,
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask)
    x_xor = tl.bitwise_xor(x, x_xor_value)
    res = tl.where(x_xor > 0, x, x_xor)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_int = x.view(-1)
        out_int = out.view(-1)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _bitwise_xor_where_kernel[grid](
            x_int, out_int, n_elements,
            self.bitwise_xor_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
