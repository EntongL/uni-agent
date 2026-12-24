import torch
import triton
import triton.language as tl


@triton.jit
def _mean_multiply_kernel(X_ptr, OUT_ptr, multiplier,
                          N, C, H, W,
                          BLOCK_HW: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_start = pid_hw * BLOCK_HW
    hw_offsets = hw_start + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offsets < (H * W)

    HW = H * W
    CW = C * HW

    acc = tl.zeros((BLOCK_HW,), dtype=X_ptr.dtype.element_ty)
    for c in tl.range(C):
        offsets = pid_n * CW + c * HW + hw_offsets
        vals = tl.load(X_ptr + offsets, mask=hw_mask)
        acc += vals

    acc = acc / C
    acc = acc * multiplier

    out_offsets = pid_n * HW + hw_offsets
    tl.store(OUT_ptr + out_offsets, acc, mask=hw_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        # output shape (N, 1, H, W), contiguous -> flat size N*HW
        out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)

        BLOCK_HW = triton.next_power_of_2(HW)
        grid = (N, triton.cdiv(HW, BLOCK_HW))
        _mean_multiply_kernel[grid](
            x, out, self.multiplier,
            N, C, H, W,
            BLOCK_HW=BLOCK_HW,
        )
        return out
