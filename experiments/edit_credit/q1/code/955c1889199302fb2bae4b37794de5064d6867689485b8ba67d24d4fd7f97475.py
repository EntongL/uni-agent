import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_log_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    neg_inf = tl.full([1], float('-inf'), dtype=tl.float32)
    is_neg_inf = (x == neg_inf)
    result = tl.log(is_neg_inf.to(tl.float32))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK = 128
        grid_0 = (n_elements + BLOCK - 1) // BLOCK
        grid = (grid_0, 1, 1)
        _isneginf_log_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
