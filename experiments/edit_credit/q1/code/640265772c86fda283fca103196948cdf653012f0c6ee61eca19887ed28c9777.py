import torch
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(out_ptr, start, step, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    tl.store(out_ptr + offs, start + step * offs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.input_dim = input_dim
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        sorted_indices = torch.argsort(x, dim=-1)
        n = (self.arange_end - self.arange_start) // self.arange_step
        arange_tensor = torch.empty(n, dtype=torch.int64, device=x.device)
        BLOCK = 128
        _arange_kernel[(triton.cdiv(n, BLOCK),)](
            arange_tensor, self.arange_start, self.arange_step, n,
            BLOCK=BLOCK, num_warps=4)
        return arange_tensor[sorted_indices]
