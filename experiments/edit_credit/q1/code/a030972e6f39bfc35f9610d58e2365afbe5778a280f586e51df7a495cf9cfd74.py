import torch
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(x_ptr, out_ptr, H, W, shift_h, shift_w, modulus,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = H * W
    for start in range(pid * BLOCK, total, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        oh = idx // W
        ow = idx % W
        ih = (oh - shift_h) % H
        iw = (ow - shift_w) % W
        src = ih * W + iw
        val = tl.load(x_ptr + src)
        s = tl.where(val >= 0, 1.0, -1.0)
        q = tl.math.floor(val / modulus + 0.5 * s)
        res = val - q * modulus
        tl.store(out_ptr + idx, res)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amounts, modulus):
        super(ModelNew, self).__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        shift_h = self.shift_amounts[0]
        shift_w = self.shift_amounts[1]
        BLOCK = 1024
        grid = (256,)
        _roll_fmod_kernel[grid](x, out, H, W, shift_h, shift_w, self.modulus,
                                BLOCK=BLOCK, num_warps=4)
        return out
