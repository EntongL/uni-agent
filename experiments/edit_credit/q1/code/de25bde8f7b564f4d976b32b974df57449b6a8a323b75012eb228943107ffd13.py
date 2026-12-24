import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xf = tl.floor(x)
    # masked-out lanes must not contribute; use -inf so max ignores them
    xf = tl.where(mask, xf, float("-inf"))
    m = tl.max(xf, 0)
    tl.atomic_max(OUT, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        # scalar accumulator initialized to -inf (float32)
        if x.is_floating_point():
            init_val = float("-inf")
            out = torch.empty((), device=x.device, dtype=x.dtype)
            out.fill_(init_val)
        else:
            out = torch.empty((), device=x.device, dtype=x.dtype)
            out.fill_(torch.iinfo(x.dtype).min)
        # one program handles BLOCK_SIZE elements; grid covers N
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _floor_max_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
