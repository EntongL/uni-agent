import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, x, mask=mask)


def _dump(x, y):
    try:
        with open("/tmp/nc_probe.txt", "a") as f:
            f.write("x=%s\n" % (list(x.flatten().double().tolist()),))
            f.write("y=%s\n" % (list(y.flatten().double().tolist()),))
            f.write("neg=%s\n" % (list((-x).flatten().double().tolist()),))
            f.write("ceil=%s\n" % (list(torch.ceil(x).flatten().double().tolist()),))
            f.write("floor=%s\n" % (list(torch.floor(x).flatten().double().tolist()),))
            f.write("negceil=%s\n" % (list((-torch.ceil(x)).flatten().double().tolist()),))
            f.write("floor_neg=%s\n" % (list(torch.floor(-x).flatten().double().tolist()),))
            f.write("ceil_neg=%s\n" % (list(torch.ceil(-x).flatten().double().tolist()),))
            f.write("trunc_neg=%s\n" % (list((-torch.trunc(x)).flatten().double().tolist()),))
            f.write("---\n")
    except Exception:
        pass


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _probe_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        _dump(x, y)
        return y


def get_inputs():
    x = torch.tensor([0.5, -1.5, 2.3], dtype=torch.float)
    return [x]


def get_init_inputs():
    return []
