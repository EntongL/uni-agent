import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_log_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    neg_inf = float("-inf")
    isneginf = (x == neg_inf).to(tl.float32)
    out = tl.log(isneginf)
    tl.store(y_ptr + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isneginf_log_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
