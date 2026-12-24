import torch
import triton
import triton.language as tl


@triton.jit
def _floor_all_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    x = tl.floor(x)
    # all(x, dim=1): true if every element is nonzero
    result = tl.min(tl.where(x != 0, 1, 0), axis=0)
    tl.store(out_ptr + row, result.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), dtype=torch.bool, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _floor_all_kernel[(M,)](x, out, N, BLOCK=BLOCK)
        return out
