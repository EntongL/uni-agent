import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for tile in range(pid, n, num_progs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        result = tl.exp(vals) - 1.0
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        n = x.shape[0]
        out = torch.empty(n, device=x.device, dtype=x.dtype)
        BLOCK = 256
        _expm1_diag_kernel[(256,)](x, out, n, BLOCK=BLOCK, num_warps=4)
        return out
