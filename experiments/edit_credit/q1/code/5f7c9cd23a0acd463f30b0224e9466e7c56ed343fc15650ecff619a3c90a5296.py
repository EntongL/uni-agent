import torch
import triton
import triton.language as tl


@triton.jit
def _kflip_clip(inp_ptr, out_ptr, size):
    idx = tl.program_id(0)
    v = tl.load(inp_ptr + size - 1 - idx)
    v = tl.minimum(tl.maximum(v, -1.0), 1.0)
    tl.store(out_ptr + idx, v)


def _pow2_at_least(v):
    b = 1
    while b < v:
        b = b << 1
    return b


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1)
        out = torch.empty_like(flat)
        size = out.shape[0]
        BLOCK = _pow2_at_least(size)
        _kflip_clip[(1,)](flat, out, size, BLOCK=BLOCK)
        return out.reshape(x.shape)
