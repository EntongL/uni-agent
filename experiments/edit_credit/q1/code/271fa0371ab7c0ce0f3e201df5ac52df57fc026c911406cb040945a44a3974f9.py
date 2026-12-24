import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    isnan_mask = (x != x)  # NaN is the only value not equal to itself
    tl.store(OUT + block_index, isnan_mask, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, device):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape, device=device))

    def forward(self):
        X = self.tensor
        n_elements = X.numel()
        OUT = torch.empty(X.shape, device=X.device, dtype=torch.bool)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_kernel[grid](X, OUT, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return OUT
