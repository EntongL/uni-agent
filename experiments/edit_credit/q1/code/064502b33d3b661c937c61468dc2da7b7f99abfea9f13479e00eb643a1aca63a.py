import torch
import triton
import triton.language as tl


@triton.jit
def _lnfmod_kernel(Xp, OUTp, MODV, total, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    msk = offs < total
    raw = tl.load(Xp + offs, mask=msk, other=0)
    rawu = raw.to(tl.uint32) & 1
    invu = 1 - rawu
    nf = invu.to(tl.float32)
    outv = tl.fma(nf, 1.0, 0.0)
    mf = MODV.to(tl.float32)
    q = tl.floor(outv / mf)
    rm = outv - q * mf
    rm = tl.where(rm == 0.0, 0.0, rm)
    rm = tl.where(msk, rm, 0.0)
    tl.store(OUTp + offs, rm, mask=msk)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        dev = x.device
        out = torch.empty((numel,), dtype=torch.float32, device=dev)
        xs = x.view(-1)
        BLOCK_SIZE = 128
        nprog = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        _lnfmod_kernel[(int(nprog),)](xs, out, self.mod_value, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
