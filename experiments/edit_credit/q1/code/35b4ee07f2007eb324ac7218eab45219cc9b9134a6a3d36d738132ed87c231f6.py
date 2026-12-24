import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_c_scalar_kernel(Xp, Sp, Op,
                          nC, nH, nW,
                          BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr,
                          C_OFF: tl.constexpr):
    r0 = tl.program_id(0)
    r1 = tl.program_id(1)
    r2 = tl.program_id(2)
    s = tl.load(Sp)

    base = ((r0 * nC + r1) * nH + r2) * nW
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for ch in tl.static_range(C_OFF, C_OFF + BLOCK_C):
        ptr = Xp + base + ch * nH * nW + tl.arange(0, BLOCK_H)
        acc += tl.load(ptr).to(tl.float32)
    inv = 1.0 / tl.cast(nC, tl.float32)
    acc = acc * inv * s
    optr = Op + ((r0 * nH + r1) * nW + r2) + tl.arange(0, BLOCK_H)
    tl.store(optr, acc.to(Op.dtype.element_ty))


def _launch(x, scalar_tensor, out, num_features):
    batch_size, _, H, W = x.shape
    BLOCK_H = 128
    assert H % BLOCK_H == 0
    CH = 32
    while CH > num_features and CH % 2 == 0:
        CH //= 2
    while num_features % CH != 0:
        CH *= 2
    grid = (batch_size, H, W // BLOCK_H)
    for c0 in range(0, num_features, CH):
        _mean_c_scalar_kernel[(grid,)](
            x, scalar_tensor, out,
            num_features, H, W,
            BLOCK_C=CH, BLOCK_H=BLOCK_H, C_OFF=c0,
        )


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.scalar_tensor = torch.scalar_tensor(1.0)
        self.num_features = int(num_features)

    def forward(self, x):
        scalar = self.scalar_tensor
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1, x.shape[2], x.shape[3]),
                          device=x.device, dtype=x.dtype)
        _launch(x, scalar, out, self.num_features)
        return out
