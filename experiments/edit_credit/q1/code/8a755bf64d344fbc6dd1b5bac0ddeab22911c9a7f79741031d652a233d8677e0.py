import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_isinf_kernel(X, INIT_T, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_off < n_elements
    x = tl.load(X + block_off, mask=mask)
    init_val = tl.load(INIT_T)
    mx = tl.maximum(x, init_val)
    pos_inf = float("inf")
    neg_inf = float("-inf")
    isinf = (mx == pos_inf) | (mx == neg_inf)
    tl.store(OUT + block_off, isinf, mask=mask)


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
