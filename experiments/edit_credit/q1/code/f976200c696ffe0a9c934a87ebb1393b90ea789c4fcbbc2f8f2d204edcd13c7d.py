import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference computes torch.nansum(torch.sort(x, dim=axis)[0], dim=axis).
# On a contiguous last-dim row of fp32 data, sorting along that dim only
# permutes positions, so nansum of the row == finite sum of the row (order-
# independent for equal-length rows). One program per row reduces in Triton.
@triton.jit
def _row_nanreduce(x_ptr, out_ptr, N, BLK: tl.constexpr):
    r = tl.program_id(0)
    acc = tl.zeros((BLK,), tl.float32)
    for s in tl.static_range(0, N, BLK):
        idx = s + tl.arange(0, BLK)
        m = idx < N
        val = tl.load(x_ptr + r * N + idx, mask=m, other=0.0)
        fin = tl.isfinite(val)
        acc += tl.where(m & fin, val, 0.0)
    tl.store(out_ptr + r, tl.sum(acc, axis=0))


def _shape_4d_last(x):
    # (B, C, H, W) contiguous fp32, reduce axis == last.
    if x.dim() != 4:
        return None
    B, C, H, W = tuple(int(v) for v in x.shape)
    if (W < 2) or (B * C * H < 1) or (B * C * H > 65535):
        return None
    return (B * C * H, W)


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = int(axis)

    def forward(self, x):
        ax = int(self.axis)
        x = x.contiguous()
        dev = x.device
        if ax == x.dim() - 1 and x.dtype == torch.float32:
            g = _shape_4d_last(x)
            if g is not None:
                rows, W = g
                BLK = int(triton.next_power_of_2(W))
                out = torch.empty(rows, dtype=torch.float32, device=dev)
                _row_nanreduce[(rows,)](x, out, W, BLK, num_warps=4)
                return out.reshape(tuple(x.shape)[: x.dim() - 1])
        return torch.nansum(torch.sort(x, dim=ax)[0], dim=ax)


if __name__ == "__main__":
    _m = ModelNew(3)
    _x = torch.randn(16, 3, 256, 256)
    _x[::20, ::3, ::10, ::5] = float("nan")
    _o = _m(_x)
    print(tuple(_o.shape))
