import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, Out, M, N, BLOCK_SIZE: tl.constexpr):
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    total = 0
    for off in range(0, M * N, BLOCK_SIZE):
        mask = off < M * N
        a = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(Y + off, mask=mask, other=0.0).to(tl.float32)
        diff = a - b
        acc += tl.sum(diff * diff)
        total += tl.sum(tl.where(mask, 1.0, 0.0))
    norm = total.to(tl.float32)
    if norm > 0.0:
        norm = norm + (-1.0)
    distance = tl.sqrt(acc / norm)
    pi = 3.141592653589793
    sinc = tl.where(distance == 0.0, 1.0, tl.sin(pi * distance) / (pi * distance))
    tl.store(Out, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (1,)
        _dist_sinc_kernel[grid](x, y, out, x.shape[0], x.shape[1], BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return []
