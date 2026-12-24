import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(
    x_ptr, w_ptr, out_ptr,
    HW, NCHW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < NCHW
    idx = tl.where(mask, offs, 0)
    c = (idx // HW) % 3
    w = tl.load(w_ptr + c, mask=mask, other=0.0)
    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    t = tl.math.tanh(x)
    # PReLU(t): F.elu(t, -w) = max(t,0) + min(t*w,0)  (exact F.PReLU, x=t)
    p = tl.maximum(t, 0.0) + tl.minimum(t * w, 0.0)
    tl.store(out_ptr + idx, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters=3):
        super().__init__()
        self.prelu = nn.PReLU(int(num_parameters))

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        HW = shp[2] * shp[3]
        NCHW = x.numel()
        out = torch.empty_like(x)
        grid = (triton.cdiv(NCHW, 1024),)
        _tanh_prelu_kernel[grid](
            x, self.prelu.weight.data, out, HW, NCHW, BLOCK=1024,
        )
        return out
