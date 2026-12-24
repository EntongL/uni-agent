import torch
import triton
import triton.language as tl


@triton.jit
def _ascend_lnot_fmod(XPtr, YPtr, MODV, TOTAL, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    keep = offs < TOTAL

    # bool lane lifted to int32 (0/1); torch.logical_not == (bit == 0)
    b = tl.load(XPtr + offs, mask=keep, other=0).to(tl.int32)
    lnot = (b == 0).to(tl.int32)

    # promote to fp32 then torch.fmod(lnot, MODV); values in {0,1}, MODV>0 here
    xf = lnot.to(tl.float32)
    q = tl.math.trunc(tl.fdiv(xf, MODV))
    yf = xf - q * MODV

    tl.store(YPtr + offs, yf, mask=keep)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = int(input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        ys = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        Xf = x.reshape(-1)
        Yf = ys.reshape(-1)
        BS = 32
        _ascend_lnot_fmod[(triton.cdiv(n, BS),)](Xf, Yf, self.mod_value, n, BLOCK_SIZE=BS)
        return ys
