import torch
import triton
import triton.language as tl


@triton.jit
def _k1d(x_ptr, o_ptr, n):
    acc = 1
    for k in tl.range(0, n):
        v = tl.load(x_ptr + k)
        acc = acc & (v != 0)
    tl.store(o_ptr, acc)


@triton.jit
def _k2d(x_ptr, o_ptr, n0, n1):
    for k in tl.range(0, n0):
        acc = 1
        for j in tl.range(0, n1):
            v = tl.load(x_ptr + k + j * n0)
            acc = acc & (v != 0)
        tl.store(o_ptr + k, acc)


@triton.jit
def _k3d(x_ptr, o_ptr, n0, n1, n2):
    for a in tl.range(0, n0):
        for b in tl.range(0, n1):
            acc = 1
            for c in tl.range(0, n2):
                v = tl.load(x_ptr + (a * n1 + b) * n2 + c)
                acc = acc & (v != 0)
            tl.store(o_ptr + a * n1 + b, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        r = xc.dim()
        if r == 1:
            out = torch.empty((1,), dtype=torch.bool, device=x.device)
            _k1d[(1,)](xc, out, int(xc.shape[0]))
            return out
        if r == 2:
            n0 = int(xc.shape[0]); n1 = int(xc.shape[1])
            out = torch.empty((n0,), dtype=torch.bool, device=x.device)
            _k2d[(1,)](xc, out, n0, n1)
            return out
        if r == 3:
            n0 = int(xc.shape[0]); n1 = int(xc.shape[1]); n2 = int(xc.shape[2])
            out = torch.empty((n0, n1), dtype=torch.bool, device=x.device)
            _k3d[(1,)](xc, out, n0, n1, n2)
            return out
        return torch.all(torch.unsqueeze(xc, self.dim), dim=-1)

    def get_inputs(self):
        x = torch.tensor([1, 2, 3])
        return [x]
