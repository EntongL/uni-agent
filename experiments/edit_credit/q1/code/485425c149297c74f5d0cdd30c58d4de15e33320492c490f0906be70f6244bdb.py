import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_log1p_kernel(
    X,
    Out,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask)
        y = tl.maximum(x, 0.0)
        y = tl.log(1.0 + y)
        tl.store(Out + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_log1p_kernel[grid](
            x,
            out,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
