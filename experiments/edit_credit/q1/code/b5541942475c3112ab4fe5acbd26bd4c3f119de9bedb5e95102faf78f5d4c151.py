import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, Out, NUM_TILES, NUMEL, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for t in range(NUM_TILES):
        idx = t * BLOCK_SIZE + offs
        mask = idx < NUMEL
        a = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(Y + idx, mask=mask, other=0.0).to(tl.float32)
        diff = a - b
        acc += diff * diff
    sq = tl.sum(acc, 0)
    distance = tl.sqrt(sq / NUMEL)
    pi = 3.141592653589793
    sinc = tl.where(distance == 0.0, 1.0, tl.sin(pi * distance) / (pi * distance))
    tl.store(Out, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        numel = x.numel()
        num_tiles = triton.cdiv(numel, BLOCK_SIZE)
        _dist_sinc_kernel[(1,)](x, y, out, num_tiles, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return []
