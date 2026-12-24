import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_neq_kernel(x_ptr, out_ptr, n_elements, check_nan, compare_neq, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        if check_nan:
            result = (x != x)
        else:
            result = tl.zeros([BLOCK], dtype=tl.int1)
        if compare_neq:
            if check_nan:
                result = result
            else:
                result = (x != 0)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, check_nan: bool, compare_neq: bool):
        super().__init__()
        self.check_nan = check_nan
        self.compare_neq = compare_neq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _isnan_neq_kernel[grid](
            x, out, n_elements, self.check_nan, self.compare_neq,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
