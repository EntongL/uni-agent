import torch
import triton
import triton.language as tl


@triton.jit
def _log_expm1_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    base = pid * BLOCK
    # Grid-stride over tiles; each program handles BLOCK elements per step.
    for _ in tl.range(0, numel, stride * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < numel
        v = tl.load(x_ptr + offs, mask=m, other=1.0)
        # Literal operator: expm1(log(x)) = exp(log(x) - 1).
        r = tl.exp(tl.log(v) - 1.0)
        tl.store(out_ptr + offs, r, mask=m)
        base += stride * BLOCK


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 32
        grid = (256,)
        _log_expm1_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
