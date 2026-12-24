import torch
import triton
import triton.language as tl


@triton.jit
def _max_roll_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr, max_val, shift_amount):
    pid_m = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    # source index for torch.roll: out[m,n] = x[m, (n - shift) % N]
    src = (offs_n - shift_amount) % N
    x = tl.load(x_ptr + pid_m * N + src, mask=mask)
    x = tl.maximum(x, max_val)
    tl.store(out_ptr + pid_m * N + offs_n, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        ndim = x.dim()
        if ndim == 2:
            M, N = x.shape
        elif ndim == 1:
            M, N = 1, x.shape[0]
        else:
            N = x.shape[self.input_size]
            M = x.numel() // N

        BLOCK_N = 128
        grid = (M, triton.cdiv(N, BLOCK_N))
        _max_roll_kernel[grid](x, out, M, N, BLOCK_N, self.max_val, self.shift_amount)
        return out
