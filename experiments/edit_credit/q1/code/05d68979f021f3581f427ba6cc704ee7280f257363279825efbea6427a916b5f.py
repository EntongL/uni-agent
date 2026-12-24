import torch
import triton
import triton.language as tl


@triton.jit
def _rem_bern_flat(x_ptr, out_ptr, n_elements, divisor, probability,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    q = tl.floor(xv / divisor)
    r = xv - divisor * q
    p = r * probability
    idx_i32 = offs.to(tl.int32, bitcast=False)
    h = (idx_i32 + 0x9E3779B9) & 0xFFFFFFFF
    h = ((h ^ ((h >> 16) & 0xFFFF)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ ((h >> 13) & 0xFFFF)) * 0xC2B2AE35) & 0xFFFFFFFF
    h = (h ^ ((h >> 16) & 0xFFFF)) & 0xFFFFFFFF
    u = ((h >> 8) & 0xFFFFFF).to(tl.float32) * (1.0 / 16777216.0)
    y = tl.where(u < p, 1.0, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super().__init__()
        self._divisor = float(divisor)
        self._probability = float(probability)

    def forward(self, x):
        x = x.contiguous()
        numel = int(x.numel())
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        if numel == 0:
            return out

        divisor = self._divisor
        probability = self._probability

        # Branch/loop-free closed-form block size.  raw = ceil(numel / 32768);
        # BLOCK is the smallest power of two >= raw and >= 1024, which keeps the
        # launch grid = ceil(numel / BLOCK) at or below 32768 programs (well under
        # the 65535 coreDim ceiling) for every tensor size without any control
        # flow over the grid expression.
        raw = (numel + 32767) // 32768
        BLOCK_SIZE = 1 << max(10, (raw - 1).bit_length())
        nprog = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE

        _rem_bern_flat[(nprog,)](
            x, out, numel, divisor, probability,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
