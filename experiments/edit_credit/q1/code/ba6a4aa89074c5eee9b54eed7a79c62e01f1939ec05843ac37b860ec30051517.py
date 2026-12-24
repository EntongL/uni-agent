import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k(x_ptr, w_ptr, out_ptr, C, HW,
       NUM_EL, TPB, NPG,
       BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * TPB + tl.arange(0, BLOCK_SIZE)
    m = base < NUM_EL
    n = base // (C * HW)
    r = base - n * (C * HW)
    c = r // HW
    hwi = r - c * HW
    w = tl.load(w_ptr + c, mask=m, other=0.0)
    p = x_ptr + base
    x1 = tl.load(p, mask=m, other=0.0)
    s1 = tl.maximum(x1, 0.0)
    n1 = w * tl.minimum(x1, 0.0)
    p1 = s1 + n1
    ss = tl.sum(p1 * p1)
    nr = tl.rsqrt(ss + 1e-12)
    x2 = tl.load(p, mask=m, other=0.0)
    s2 = tl.maximum(x2, 0.0)
    n2 = w * tl.minimum(x2, 0.0)
    p2 = s2 + n2
    tl.store(out_ptr + base, p2 * nr, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        NUM_EL = N * C * HW
        w = self.prelu.weight
        if w.dim() != 1 or w.numel() != C:
            w = torch.full((C,), w.reshape(-1)[0].item(), dtype=w.dtype, device=x.device)
        w = w.contiguous()

        BLOCK_SIZE = 256
        NPG = 256
        TPB = triton.cdiv(NUM_EL, NPG)
        out = torch.empty_like(x)
        _k[(NPG,)](x, w, out, C, HW, NUM_EL, TPB, NPG, BLOCK_SIZE=BLOCK_SIZE)
        return out
