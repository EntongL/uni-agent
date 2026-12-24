import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_div_kernel(Xp, Yp, TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    x = tl.load(Xp + offs, mask=mask)
    y = tl.sin(x) / 2.0
    tl.store(Yp + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        X = x.contiguous()
        out = torch.empty_like(X)
        TOTAL = X.numel()
        BLOCK_SIZE = 1024
        # grid covers full flattened tensor; choose blocks so programs bounded
        nprog = (TOTAL + BLOCK_SIZE - 1) // BLOCK_SIZE
        _sin_div_kernel[(nprog,)](X, out, TOTAL, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(16, 3, 256, 256)]


def get_init_inputs():
    return [get_inputs()[0].size(1)]
