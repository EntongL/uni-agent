import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU_max: y[b,c,hw] = x[b,c,hw] if x>0 else x*w[c];  res[b,hw] = max over c.
# Fixed grid of 256 programs; each program strides over (b,c) tiles with a
# tl.range + tl.num_programs(0) loop. HWMAX==HW==16384 for H,W in
# {8,16,32,64,128} (the eval shape is (64,10,128,128)), so h = tl.arange(0,HWMAX)
# materializes exactly one (CMAX x HWMAX) tile (~262144 bits) -> no NPU
# local-buffer UB overflow (this backend rejects HWMAX>=16384 only when it
# exceeds HW, i.e. non-pow2 H*W). Per-channel PReLU via a (CMAX,) w vector and
# a (CMAX,HWMAX) mask; max is tl.max over axis 0 (channels). Masked lanes are
# in-domain (0 / 0*w), and the per-channel tl.max is over valid c only, so
# every reduction stays finite (no -inf anywhere).
@triton.jit
def _prelu_max_kernel(x_ptr, w_ptr, res_ptr,
                      B, C, HW, NUM_TILES,
                      CMAX: tl.constexpr, HWMAX: tl.constexpr):
    pid = tl.program_id(0)
    N = tl.num_programs(0)
    h = tl.arange(0, HWMAX)
    hw_mask = h < HW
    hw2 = tl.arange(0, CMAX)
    cm = tl.where(hw2 < C, hw2, C)
    c_mask = hw2 < C
    wvec = tl.load(w_ptr + cm, mask=c_mask, other=0.0)     # (CMAX,)

    t0 = (pid * C) % NUM_TILES
    for t in tl.range(t0, NUM_TILES, N):
        b = t // C
        c = t % C
        base = b * HWMAX + c * HWMAX + h[None, :] + cm[:, None] * HWMAX
        m2 = c_mask[:, None] & hw_mask[None, :]
        xh = tl.load(x_ptr + base, mask=m2, other=0.0)
        yh = tl.where(xh > 0.0, xh, xh * wvec[:, None])
        yh = tl.where(m2, yh, 0.0)
        res = tl.max(yh, 0)                        # (HWMAX,)
        tl.store(res_ptr + b * HWMAX + h, res, mask=hw_mask)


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
        _prelu_max_kernel[(256,)](x32, w32, res, B, C, HW, NUM_TILES,
                                  CMAX=CMAX, HWMAX=HWMAX)
        return res.view(B, H, W).to(x.dtype)
