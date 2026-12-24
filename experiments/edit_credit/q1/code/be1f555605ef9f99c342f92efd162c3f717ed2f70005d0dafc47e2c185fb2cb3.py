import torch
import triton
import triton.language as tl


@triton.jit
def _xor_where_kernel(x_ptr, out_ptr, n_elements, xor_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Bitwise XOR as unsigned int32: bit-exact match to torch.bitwise_xor(int32).
    xu = x.to(tl.uint32)
    xv = (xu ^ xor_value.to(tl.uint32)).to(x.dtype)
    # torch.where(x_xor > 0, x, x_xor)
    out = tl.where(xv > 0, x, xv)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _xor_where_kernel[grid](
            x, out, n_elements, self.bitwise_xor_value, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
