import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_elementwise(x_ptr, o_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(x_ptr + block_off, mask=block_mask)
    isnan_flag = x != x  # NaN is the only value not equal to itself
    tl.store(o_ptr + block_off, isnan_flag.to(tl.int8), mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, device):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape, device=device))

    def forward(self):
        inp = self.tensor
        out = torch.empty(inp.shape, device=inp.device, dtype=torch.bool)
        n_elements = inp.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_elementwise[(grid,)](inp, out.view(torch.int8), n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
