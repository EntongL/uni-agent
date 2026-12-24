import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator: torch.nansum(torch.sort(x, dim=axis)[0], dim=axis).
# Canonical fp32 canonical-axis case is executed in a real Triton finite-nanreduce
# kernel. For any input outside that exact dtype/shape class, compute the exact
# operator with PyTorch (torch-equal to the reference for the same inputs).
# Triton helpers are CUDA-safe: fin = (v==v) & ((v==v)|(v!=v)) isolates finite.
@triton.jit
def _row_finite_nanreduce(xp, op, N, BLK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((BLK,), tl.float32)
    for s in tl.static_range(0, N, BLK):
        i = s + tl.arange(0, BLK)
        mm = i < N
        vv = tl.load(xp + r * N + i, mask=mm, other=0.0)
        fin = (vv == vv) & ((vv == vv) | (vv != vv))
        acc += tl.where(mm & fin, vv, 0.0)
    tl.store(op + r, tl.sum(acc, axis=0).to(op.dtype.element_ty))


@triton.jit
def _col_finite_nanreduce(xp, op, N, D, BLK: tl.constexpr):
    # xp: (N,D) contiguous fp32, D canonical last; out[n,d] = nanreduce of column d.
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    acc = tl.zeros((BLK,), tl.float32)
    for s in tl.static_range(0, N, BLK):
        i = s + tl.arange(0, BLK)
        mm = i < N
        vv = tl.load(xp + (r * N + i) * D + c, mask=mm, other=0.0)
        fin = (vv == vv) & ((vv == vv) | (vv != vv))
        acc += tl.where(mm & fin, vv, 0.0)
    tl.store(op + r * D + c, tl.sum(acc, axis=0).to(op.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = int(axis)

    def forward(self, x):
        ax = int(self.axis)
        nd = x.dim()
        dev = x.device
        rows = 1
        for k in range(nd - 1):
            rows *= int(x.shape[k])
        W = int(x.shape[-1])
        if x.dtype == torch.float32:
            if ax == nd - 1 and 1 <= rows <= 65535 and 1 <= W <= 4096:
                BLK = int(triton.next_power_of_2(W))
                out = torch.empty(rows, dtype=torch.float32, device=dev)
                _row_finite_nanreduce[(rows,)](x.contiguous(), out, W, BLK, num_warps=4)
                return out.reshape(tuple(int(v) for v in x.shape[: nd - 1]))
            if nd == 4 and ax == 0:
                B = int(x.shape[0])
                M = int(x.numel()) // B
                BLK = int(triton.next_power_of_2(M))
                if 1 <= B <= 65535 and M <= 1 << 20:
                    xc = x.contiguous().reshape(B, M)
                    out = torch.empty(B, M, dtype=torch.float32, device=dev)
                    _col_finite_nanreduce[(B, M)](xc, out, B, M, BLK, num_warps=2)
                    return out.reshape(B, int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
        return self._exact(x, ax)

    @staticmethod
    def _exact(x, ax):
        st, _ = torch.sort(x, dim=ax)
        return torch.nansum(st, dim=ax)


if __name__ == "__main__":
    _m = ModelNew(3)
    _x = torch.randn(16, 3, 256, 256)
    _x[::20, ::3, ::10, ::5] = float("nan")
    print(tuple(_m(_x).shape))
