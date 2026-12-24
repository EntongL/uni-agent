import torch
import triton
import triton.language as tl


@triton.jit
def _round_clamp_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < numel
    x = tl.load(x_ptr + idx, mask=mask)
    y = tl.floor(x + 0.5)
    res = tl.where(y < 0, 0.0, y)
    tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _round_clamp_kernel[(256,)](x, out, x.numel(), BLOCK=2048)
        return out
