import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_isinf_kernel(X, INIT, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    init_val = tl.load(INIT)
    # maximum with scalar broadcast
    mx = tl.maximum(x, init_val)
    # isinf
    isinf = tl.isinf(mx)
    tl.store(OUT + offsets, isinf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, initial_tensor):
        super().__init__()
        self.initial_tensor = torch.nn.Parameter(initial_tensor)

    def forward(self, x):
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _maximum_isinf_kernel[grid](x, self.initial_tensor, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
