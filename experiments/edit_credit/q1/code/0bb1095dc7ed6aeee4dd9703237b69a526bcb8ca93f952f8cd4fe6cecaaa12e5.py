import torch
import triton
import triton.language as tl


@triton.jit
def _k_clip_mean_tail2d(Xp, Op, C, rinv, hi, BR: tl.constexpr):
    pid = tl.program_id(0)
    b = Xp + pid.to(tl.int64) * C
    o0 = tl.arange(0, BR)
    ok = o0 < C
    x = tl.load(b + o0, mask=ok, other=0.0)
    xc = tl.minimum(tl.maximum(x, 0.0), hi)
    tl.store(Op + pid, (tl.sum(xc) * rinv).to(Op.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        x0 = x
        if not x0.is_contiguous():
            x0 = x0.contiguous()
        d = x0.dim()
        rax = self.mean_value
        if rax < 0:
            rax = rax + d
        rlen = int(x0.shape[rax])
        mshape = tuple(int(s) for s in list(x0.shape)[:rax]) + tuple(int(s) for s in list(x0.shape)[rax + 1:])
        if (rax == d - 1) and (d == 2):
            A2 = x0
            A2c = int(A2.shape[1])
        else:
            A2 = x0.movedim(rax, d - 1).contiguous().reshape((-1, rlen))
            A2c = int(A2.shape[1])
        nr = int(A2.shape[0])
        rinv = 1.0 / float(A2c)
        hi = float(self.clip_value)
        BR = triton.next_power_of_2(int(A2c))
        ov = torch.empty((nr,), device=x0.device, dtype=x0.dtype)
        _k_clip_mean_tail2d[(nr,)](A2, ov, A2c, rinv, hi, BR=BR)
        return ov.reshape(mshape)
