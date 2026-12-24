import torch
import triton
import triton.language as tl


@triton.jit
def _diag_x_kernel(x_ptr, out_ptr, HW, N: tl.constexpr):
    # DIAGNOSTIC: out = x (identity). No reduction, no arange(0,N) (uses arange(0,256)).
    # Confirms whether the b/hw -> c*HW+base pointer layout reads the correct element.
    HWn = HW
    num_prog = tl.num_programs(0)
    pid0 = tl.program_id(0)

    for r in tl.range(pid0, HWn, num_prog):
        b = r // HW
        hw = r % HW
        base = b * N * HW + hw
        idx = tl.arange(0, 256)
        m = idx < N
        for c in tl.static_range(N):
            v = tl.load(x_ptr + c * HW + base, mask=m, other=0.0)
            tl.store(out_ptr + c * HW + base, v, mask=m)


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
        _diag_x_kernel[grid](x, out, HW, N=C)
        return out
