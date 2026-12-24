import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_gather(X, Y, LS, Out, n, rows, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for r in range(pid, rows, num):
        for i in range(0, n, BLOCK):
            offs = (r * n + i + tl.arange(0, BLOCK)) * n
            tl.store(Out + offs, (X + offs) == (Y + offs) + tl.load(LS + r))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        b, w, h = x.shape
        n = w * h
        rows = b * w
        x2 = x.double()
        y2 = y.double()
        lx = torch.log(x2.view(rows, n).exp().sum(-1))
        ly = torch.log(y2.view(rows, n).exp().sum(-1))
        delta = lx - ly
        ls = (delta * n).to(torch.float32).contiguous()
        _eq_gather[(256,)](x, y, ls, out, n, rows, BLOCK=128, num_warps=4)
        return out
