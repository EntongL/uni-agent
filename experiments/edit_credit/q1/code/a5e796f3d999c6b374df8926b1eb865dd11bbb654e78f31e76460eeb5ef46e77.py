import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_f32(Xp, Yp, Op, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < total
    xa = tl.load(Xp + offs, mask=m)
    ya = tl.load(Yp + offs, mask=m)
    eqb = (xa == ya)
    val = tl.where(eqb, 1.0, 0.0)
    val = tl.minimum(tl.maximum(val, 0.0), 1.0)
    tl.store(Op + offs, val.to(tl.float32), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        xc = x.contiguous()
        yc = y.contiguous()
        shape = x.shape
        total = xc.numel()
        out = torch.empty(shape, dtype=torch.float32, device=x.device)
        if total > 0:
            BS = 1024
            _eq_clamp_f32[(triton.cdiv(total, BS),)](xc, yc, out, total, BLOCK_SIZE=BS)
        return out
