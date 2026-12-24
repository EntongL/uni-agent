import torch
import triton
import triton.language as tl


@triton.jit
def _max_deg2rad_kernel(X_ptr, OUT_ptr,
                        M, N,
                        BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    # Each program handles one row (one element of output)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x_ptr = X_ptr + pid_m * N + offs_n
    x_vals = tl.load(x_ptr, mask=mask_n, other=float('-inf'))
    x_max = tl.max(x_vals, axis=0)
    # deg2rad: multiply by pi / 180
    deg2rad_val = x_max * (3.14159265358979323849 / 180.0)
    out_ptr = OUT_ptr + pid_m
    tl.store(out_ptr, deg2rad_val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _max_deg2rad_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
