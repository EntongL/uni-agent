import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    isnan_val = (x != x)
    tl.store(Y + block_off, isnan_val, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, device):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape, device=device))

    def forward(self):
        x = self.tensor
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
