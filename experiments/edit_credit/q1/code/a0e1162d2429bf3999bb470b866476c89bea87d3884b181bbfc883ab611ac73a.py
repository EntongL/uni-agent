import torch
import triton
import triton.language as tl


@triton.jit
def _nz_mul_kernel(
    x_ptr,
    out_ptr,
    total,
    multiplier,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    # reference semantics: keep x[i]*m at positions where x[i] != 0, else 0.
    # Because 0 * m == 0 exactly, this equals x * multiplier pointwise.
    y = x * multiplier
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        total = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _nz_mul_kernel[grid](x, out, total, self.multiplier, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 4.0], [5.0, 6.0, 0.0]])
    return [x]


def get_init_inputs():
    return [2.0]
