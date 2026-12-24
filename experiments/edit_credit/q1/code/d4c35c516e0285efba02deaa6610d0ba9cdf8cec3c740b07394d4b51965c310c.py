import torch
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_prod_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    result = 1.0
    for i in tl.range(0, N):
        result = result * tl.load(x_ptr + row * N + i)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        out = torch.empty((1, 1), dtype=x.dtype, device=x.device)
        N = shape[-1]
        _unsqueeze_prod_kernel[(1,)](x, out, N)
        return out
