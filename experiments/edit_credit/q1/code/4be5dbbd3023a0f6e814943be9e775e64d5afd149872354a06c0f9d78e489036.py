import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(x_ptr, out_ptr, N, decimals, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        factor = tl.exp2(tl.log2(10.0) * decimals.to(tl.float32))
        scaled = x * factor
        rounded = tl.where(scaled >= 0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
        r = rounded / factor
        inf = tl.abs(r) == float("inf")
        tl.store(out_ptr + offs, inf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, round_decimals: int):
        super(ModelNew, self).__init__()
        self.round_decimals = round_decimals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x, dtype=torch.bool)
        if N > 0:
            BLOCK = 1024
            grid = (256,)
            _round_isinf_kernel[grid](
                x, out, N, self.round_decimals, BLOCK=BLOCK
            )
        return out
