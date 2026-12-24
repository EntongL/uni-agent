import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, INPUT_SIZE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if INPUT_SIZE == 1:
        # sum along dim 1 -> output shape (M,), one program per row
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + pid * N + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + pid * N + offs, mask=mask, other=0.0)
        result = tl.sum(tl.where(x == y, 1.0, 0.0))
        tl.store(out_ptr + pid, result)
    else:
        # sum along dim 0 -> output shape (N,), one program per col
        offs = tl.arange(0, BLOCK)
        mask = offs < M
        x = tl.load(x_ptr + offs * N + pid, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs * N + pid, mask=mask, other=0.0)
        result = tl.sum(tl.where(x == y, 1.0, 0.0))
        tl.store(out_ptr + pid, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        inp = self.input_size
        if inp == 1:
            out = torch.empty(M, device=x.device, dtype=torch.float32)
            BLOCK = max(16, triton.next_power_of_2(N))
            _eq_sum_kernel[(M,)](x, y, out, M, N, INPUT_SIZE=1, BLOCK=BLOCK)
        else:
            out = torch.empty(N, device=x.device, dtype=torch.float32)
            BLOCK = max(16, triton.next_power_of_2(M))
            _eq_sum_kernel[(N,)](x, y, out, M, N, INPUT_SIZE=0, BLOCK=BLOCK)
        return out
