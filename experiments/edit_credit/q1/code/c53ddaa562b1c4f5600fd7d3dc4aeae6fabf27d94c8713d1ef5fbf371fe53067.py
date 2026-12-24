import torch
import triton
import triton.language as tl


@triton.jit
def _gt_any_kernel(x_ptr, threshold, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    result = tl.max(tl.where(x > threshold, 1.0, 0.0))
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor):
        super(ModelNew, self).__init__()
        self.input_tensor = input_tensor

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty(rows, dtype=torch.float32, device=x.device)
        BLOCK_N = triton.next_power_of_2(cols)
        _gt_any_kernel[(rows,)](x, self.input_tensor, out, cols, BLOCK_N=BLOCK_N)
        return out
