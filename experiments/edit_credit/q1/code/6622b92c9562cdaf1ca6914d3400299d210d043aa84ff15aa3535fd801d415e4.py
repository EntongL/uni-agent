import torch
import triton
import triton.language as tl


@triton.jit
def _log_ge_kernel(X, OUT, N, BLOCK: tl.constexpr):
    # Fixed grid of 256 programs; loop tiles with tl.num_programs(0).
    num = tl.num_programs(0)
    pid = tl.program_id(0)
    # total elements N; distribute across `num` programs
    # each program handles a contiguous chunk
    # stride over programs: step = ceil(N / num)
    step = (N + num - 1) // num
    start = pid * step
    end = tl.minimum(start + step, N)
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        x = tl.load(X + offs, mask=mask)
        lx = tl.log(x)
        result = lx >= 0
        tl.store(OUT + offs, result.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 128
        grid = (256,)
        _log_ge_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
