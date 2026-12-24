import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_ilv_relu_kernel(X, OUT, R, F,
                         BPR, RPR, BLK_F: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // RPR
    r = pid % RPR

    base_out = ((i * R + r) * F)
    base_in = (i * F)

    col0 = tl.arange(0, BLK_F)
    mask = col0 < F

    x = tl.load(X + base_in + col0, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(OUT + base_out + col0, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = int(repeat_times)

    def forward(self, x):
        x = x.contiguous()
        B, F = x.shape
        R = self.repeat_times
        out = torch.empty((B * R, F), device=x.device, dtype=x.dtype)

        BLK_F = triton.next_power_of_2(F)
        BPR = 1
        RPR = R
        grid = (B * BPR * RPR,)
        _rep_ilv_relu_kernel[grid](x, out, R, F, BPR, RPR, BLK_F=BLK_F)
        return out
