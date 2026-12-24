import torch
import triton
import triton.language as tl


@triton.jit
def _bitwise_xor_where_kernel(x_ptr, out_ptr, n_elements, xor_val, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x_xor = tl.bitwise_xor(x, xor_val)
    out = tl.where(x_xor > 0, x, x_xor)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        out = torch.empty_like(x)
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        n_elements = x_flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _bitwise_xor_where_kernel[grid](
            x_flat, out_flat, n_elements, self.bitwise_xor_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


def get_inputs():
    return [torch.randn(3, 5, 200, 200).int()]


def get_init_inputs():
    return [3, 10]
