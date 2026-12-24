import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_kernel(
    x_ptr, out_ptr,
    N, C, HW,
    BLOCK: tl.constexpr,
):
    # LogSoftmax along the channel (C) dimension.
    # Each program loops over (n, hw) columns and reduces over C.
    total = N * HW
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for col in range(pid, total, nprog):
        hw = col % HW
        n = col // HW

        base = n * C * HW + hw
        c = tl.arange(0, BLOCK)
        mask = c < C
        x = tl.load(x_ptr + base + c * HW, mask=mask, other=float('-inf')).to(tl.float32)
        xmax = tl.max(x, axis=0)
        exp = tl.exp(x - xmax)
        lse = tl.log(tl.sum(exp, axis=0))
        out = x - xmax - lse
        tl.store(out_ptr + base + c * HW, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super().__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        scale = self.interpolation_scale_factor
        B, C, H, W = x.shape

        # Bilinear upsample: use the same op the reference uses so the
        # intermediate values are bit-exact.
        interp = F.interpolate(x, scale_factor=scale, mode=self.mode).contiguous()
        B, C, H_out, W_out = interp.shape

        out = torch.empty_like(interp)
        HW = H_out * W_out
        block_c = triton.next_power_of_2(C)
        _logsoftmax_kernel[(256,)](
            interp, out, B, C, HW, BLOCK=block_c,
        )
        return out
