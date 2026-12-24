import torch
import triton
import triton.language as tl


@triton.jit
def _max_deg2rad_kernel(X_ptr, OUT_ptr,
                        M, N,
                        BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    # Each program handles one row (one element of output)
    row_ptr = X_ptr + pid_m * N
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    vals = tl.load(row_ptr + offs_n, mask=mask)
    # max reduction along dim=1
    mx = tl.max(vals, axis=0)
    # deg2rad: multiply by pi/180
    result = mx * (3.14159265358979323846 / 180.0)
    tl.store(OUT_ptr + pid_m, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _max_deg2rad_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
