import torch
import triton
import triton.language as tl


@triton.jit
def _amax_logical_not_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask = offs_m < M
    x = tl.load(x_ptr + offs_m * N + col, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    result = (m == 0)
    tl.store(out_ptr + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, axis):
        super().__init__()
        self.input_shape = input_shape
        self.axis = axis

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.axis == 0:
            out = torch.empty((N,), dtype=torch.bool, device=x.device)
            BLOCK_M = triton.next_power_of_2(M)
            _amax_logical_not_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M)
            return out
        else:
            out = torch.empty((M,), dtype=torch.bool, device=x.device)
            BLOCK_N = triton.next_power_of_2(N)
            _amax_logical_not_kernel[(M,)](x, out, N, M, BLOCK_M=BLOCK_N)
            return out
