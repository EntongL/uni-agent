import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(x_ptr, y_ptr, o_ptr, total, B: tl.constexpr,
                   IS_FLOAT: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * B
    cnt = tl.zeros((), tl.float32)
    nz = tl.zeros((), tl.float32)
    ssum = tl.zeros((), tl.float32)
    for i in tl.range(0, B):
        off = base + i
        x = tl.load(x_ptr + off)
        y = tl.load(y_ptr + off)
        t = x + y
        fin = (t == t) & ((t * t) == (t * t))
        nz_i = fin & (t != 0.0)
        cnt += tl.where(fin, 1.0, 0.0)
        nz += tl.where(nz_i, 1.0, 0.0)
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
        dim = self.scalar
        ndim = x.dim()
        if ndim == 0:
            s = torch.add(x, y)
            return torch.full_like(s, float("nan"))
        nd = dim if dim >= 0 else dim + ndim
        if nd < 0 or nd >= ndim:
            raise IndexError(
                "Dimension out of range (expected to be in range of "
                "[-%d, %d], but got %d)" % (ndim, ndim - 1, dim))
        if x.numel() == 0:
            return torch.add(x, y).sum(nd)
        total = x.numel()
        out_total = total // x.shape[nd]
        if out_total <= 256:
            grid = (out_total,)
        else:
            grid = (256,)
        out = torch.empty(out_total, device=x.device, dtype=x.dtype)
        B = max(16, triton.next_power_of_2(x.shape[nd]))
        B = min(B, 1024)
        _nansum_kernel[grid](x, y, out, total, B=B, IS_FLOAT=fp)
        return out.view(x.shape[:nd] + x.shape[nd + 1:])
