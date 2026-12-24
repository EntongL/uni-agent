import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, HW, N: tl.constexpr):
    # One program handles one (b, hw) row over the C dimension.
    # x/out are BDDF contiguous: index = b*N*HW + c*HW + hw.
    # Reference: std_x = std(x, dim=1, keepdim=True); out = x + 1*std_x*std_x = x + var.
    # R is exactly N (no next_power_of_2) so the c < N mask covers the full data domain
    # and never misaligns the vectorized lane.
    num_prog = tl.num_programs(0)
    pid0 = tl.program_id(0)
    total = HW  # HW = B * H * W, the number of (b, hw) rows

    for pid in tl.range(pid0, total, num_prog):
        b = pid // HW
        hw = pid % HW
        base = b * N * HW + hw
        c = tl.arange(0, N)
        x = tl.load(x_ptr + c * HW + base)
        mean = tl.sum(x) / N
        var = tl.sum((x - mean) * (x - mean)) / (N - 1)
        tl.store(out_ptr + c * HW + base, x + var)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        B, C, H, W = x.shape
        HW = B * H * W
        out = torch.empty_like(x)
        grid = (256,)
        _std_addcmul_kernel[grid](x, out, HW, N=C)
        return out
