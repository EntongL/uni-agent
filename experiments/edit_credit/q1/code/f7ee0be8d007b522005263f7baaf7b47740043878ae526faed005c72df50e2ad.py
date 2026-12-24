import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(x_ptr, y_ptr, o_ptr, N, B: tl.constexpr, IS_FLOAT: tl.constexpr):
    """One program = one flattened row (N contiguous elems). Returns nan/inf-aware
    row sum for float, plain row sum for int. No host-side torch op, no min/max."""
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * N
    cnt = tl.zeros((), tl.float32)
    nz = tl.zeros((), tl.float32)
    ssum = tl.zeros((), tl.float32)
    for i in tl.range(0, B):
        if i < N:
            off = base + i
            x = tl.load(x_ptr + off)
            y = tl.load(y_ptr + off)
            t = x + y
            fin = (t == t) & ((t * t) == (t * t))
            cnt += tl.where(fin, 1.0, 0.0)
            nz += tl.where(fin & (t != 0.0), 1.0, 0.0)
            ssum += tl.where(fin, t, 0.0)
    if IS_FLOAT:
        if cnt > 0.0:
            if nz == 0.0:
                val = float("nan")
            else:
                val = ssum
        else:
            val = float("nan")
    else:
        val = ssum
    tl.store(o_ptr + pid, val)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        fp = x.is_floating_point()
        if not fp:
            x = x.float()
            y = y.float()
        ndim = x.dim()
        total = int(x.numel())
        if ndim == 0:
            N = 1
            B = 1
            nrow = 1
            shape = ()
        else:
            dim = int(self.scalar)
            nd = dim if dim >= 0 else dim + ndim
            if nd < 0 or nd >= ndim:
                raise IndexError(
                    "Dimension out of range (expected to be in range of "
                    "[-%d, %d], but got %d)" % (ndim, ndim - 1, dim))
            N = int(x.shape[nd])
            if N == 0:
                N = 1
            B = int(triton.next_power_of_2(N))
            if B > 65536:
                B = 65536
            nrow = total // int(x.shape[nd])
            if nrow == 0:
                nrow = 1
            if nrow > 65536:
                nrow = 65536
            shape = x.shape[:nd] + x.shape[nd + 1:]
        out = torch.empty(nrow, device=x.device, dtype=x.dtype)
        _nansum_kernel[(nrow,)](x, y, out, N, B=B, IS_FLOAT=fp)
        return out.view(shape)
