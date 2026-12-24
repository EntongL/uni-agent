import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    isnan_val = x != x  # NaN comparison semantics elementwise
    tl.store(Y + block_offset, isnan_val, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, device):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape, device=device))

    def forward(self):
        x = self.tensor
        n_elements = x.numel()
        y = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 512
        nprog = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _isnan_kernel[(nprog,)](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
