import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU_max: y[b,c,hw] = x[b,c,hw] if x>0 else x * w[c];   res[b,hw] = max over c.
# One 1-D Triton kernel: a fixed grid of 256 programs, each striding over a
# contiguous (b,c) tile with a tl.range loop and tl.num_programs(0) stride.
# Every masked lane stays in-domain (0 / 0*w / 0>=0 -> 0), so the final scalar
# reduction over a 2D tensor is safe and needs no extra masking.
@triton.jit
def _prelu_max_kernel(x_ptr, w_ptr, res_ptr,
                      C, HW, NUM_TILES,
                      CMAX: tl.constexpr, HWMAX: tl.constexpr):
    pid = tl.program_id(0)
    N = tl.num_programs(0)
    h = tl.arange(0, HWMAX)
    hw_mask = h < HW
    hw2 = tl.arange(0, CMAX)
    cm = tl.where(hw2 < C, hw2, C)
    c_mask = hw2 < C
    wvec = tl.load(w_ptr + cm, mask=c_mask, other=0.0)  # (CMAX,)

    t0 = (pid * C) % NUM_TILES
    for t in tl.range(t0, NUM_TILES, N):
        b = t // C
        c = t % C
        # (CMAX, HWMAX) 2D tile of one (b,c) plane
        base = ((b * C + c) * HW + h)[None, :] + cm[:, None] * HW
        m2 = c_mask[:, None] & hw_mask[None, :]
        xh = tl.load(x_ptr + base, mask=m2, other=0.0)
        yh = tl.where(xh > 0.0, xh, xh * wvec[:, None])
        yh = tl.where(m2, yh, 0.0)
        res = tl.max(yh, 0)            # (HWMAX,) max over C
        tl.store(res_ptr + (b * HW + h), res, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        dev = x.device
        x32 = x.contiguous().to(torch.float32)
        w32 = self.prelu.weight.data.to(torch.float32).contiguous()
        res = torch.empty((B, HW), device=dev, dtype=torch.float32)
        CMAX = triton.next_power_of_2(C)
        HWMAX = triton.next_power_of_2(HW)
        NUM_TILES = B * C
        _prelu_max_kernel[(256,)](x32, w32, res, C, HW, NUM_TILES,
                                  CMAX=CMAX, HWMAX=HWMAX)
        return res.view(B, H, W).to(x.dtype)
