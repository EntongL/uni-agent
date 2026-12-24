import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_kernel(X, OUTf, M, N, REDUCE_COLS, BLOCK: tl.constexpr):
    # Single fused kernel: torch.any reduction along one axis, then polar(v, v).
    # REDUCE_COLS==1 -> program per row r, reduce over cols; output length M.
    # REDUCE_COLS==0 -> program per col c, reduce over rows; output length N.
    p = tl.program_id(0)
    if REDUCE_COLS:
        base = X + p * N
        anyv = tl.zeros((), dtype=tl.int1)
        for start in tl.range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            vals = tl.load(base + offs, mask=mask, other=0.0)
            nz = (vals != 0) & mask
            anyv = anyv | (tl.max(tl.where(nz, 1, 0), 0) != 0)
        oidx = p
    else:
        anyv = tl.zeros((), dtype=tl.int1)
        for start in tl.range(0, M, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < M
            vals = tl.load(X + offs * N + p, mask=mask, other=0.0)
            nz = (vals != 0) & mask
            anyv = anyv | (tl.max(tl.where(nz, 1, 0), 0) != 0)
        oidx = p
    v = anyv.to(tl.float32)
    re = v * tl.cos(v)
    im = v * tl.sin(v)
    ob = OUTf + oidx * 2
    tl.store(ob, re)
    tl.store(ob + 1, im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        rc = 1 if self.input_size != 0 else 0
        R = M if rc else N
        out_f = torch.empty((R, 2), device=x.device, dtype=torch.float32)
        _any_polar_kernel[(R,)](x, out_f, M, N, rc, BLOCK=128)
        return out_f.view(torch.complex64)
