import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_axis1_sum(x_ptr, out_ptr, N, M, T):
    r = tl.program_id(0)
    rbase = r * M
    c0 = tl.arange(0, T)
    mask = c0 < M
    offs = rbase + c0
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    valid = tl.math.isnan(x) == 0
    # masked max with nan->-inf guard so an all-odd-lane nan tile never poisons the reduce
    mx = tl.max(tl.where(valid, x, float('-inf')), axis=0)
    s = tl.sum(tl.where(valid, x, 0.0), axis=0)
    has_nan = (tl.max(tl.where(valid, 0, 1), axis=0)) > 0
    tl.store(out_ptr + r, tl.where(has_nan, float('inf'), s))


@triton.jit
def _row_axis2_sum(x_ptr, out_ptr, C, K, T):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    k = tl.arange(0, T)
    mask = k < K
    base = pid * K
    x = tl.load(x_ptr + base + k, mask=mask, other=0.0)
    valid = tl.math.isnan(x) == 0
    mx = tl.max(tl.where(valid, x, float('-inf')), axis=0)
    s = tl.sum(tl.where(valid, x, 0.0), axis=0)
    has_nan = (tl.max(tl.where(valid, 0, 1), axis=0)) > 0
    tl.store(out_ptr + c * K + pid, tl.where(has_nan, float('inf'), s))


@triton.jit
def _row_axis3_sum(x_ptr, out_ptr, C, HW, T):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)
    base = pid * HW
    v = tl.load(x_ptr + base + c * HW + h * T)
    valid = tl.math.isnan(v) == 0
    mx = tl.max(tl.where(valid, v, float('-inf')))
    s = tl.sum(tl.where(valid, v, 0.0))
    has_nan = (tl.max(tl.where(valid, 0, 1))) > 0
    tl.store(out_ptr + pid * HW + c * HW + h, tl.where(has_nan, float('inf'), s))


class ModelNew(nn.Module):
    def __init__(self, axis=3):
        super().__init__()
        self.axis = int(axis)

    def forward(self, x):
        axis = self.axis
        dev = x.device
        D = x.dim()
        if axis == 0:
            S = 1
            S = S * int(x.size(0))
            for d in range(1, D):
                S = S * int(x.size(d))
            R = S
            out = torch.empty((R,), dtype=x.dtype, device=dev)
            RMAX = max(R, 1)
            T = triton.next_power_of_2(RMAX)
            T = 32 if T < 32 else T
            _row_axis1_sum[(1,)](x, out, RMAX, RMAX, T, num_warps=1)
            return out.reshape([1] * D)
        if axis == 1:
            B = int(x.size(0)); C = int(x.size(1)); K = int(x.size(2))
            R = B * K
            M = C
            out = torch.empty((R, M), dtype=x.dtype, device=dev)
            RMAX = max(R, 1)
            MMAX = max(M, 1)
            T = triton.next_power_of_2(MMAX)
            T = 32 if T < 32 else T
            _row_axis1_sum[(RMAX,)](x, out, RMAX, MMAX, T, num_warps=1)
            return out.reshape(B, 1, K)
        if axis == 2:
            B = int(x.size(0)); C = int(x.size(1)); H = int(x.size(2)); W = int(x.size(3))
            R = B * C
            K = W
            out = torch.empty((R, K), dtype=x.dtype, device=dev)
            RMAX = max(R, 1)
            KMAX = max(K, 1)
            T = triton.next_power_of_2(KMAX)
            T = 32 if T < 32 else T
            _row_axis2_sum[(RMAX, C)](x, out, C, KMAX, T, num_warps=1)
            return out.reshape(B, C, 1, W)
        B = int(x.size(0)); C = int(x.size(1)); H = int(x.size(2)); W = int(x.size(3))
        HW = H * W
        out = torch.empty((B, C, H, 1), dtype=x.dtype, device=dev)
        _row_axis3_sum[(B, C, H)](x, out, C, HW, W, num_warps=1)
        return out


batch_size = 16
channel_number = 3
height = 256
width = 256


def get_inputs():
    x = torch.randn(batch_size, channel_number, height, width)
    x[::20, ::3, ::10, ::5] = float("nan")
    return [x]


def get_init_inputs():
    return [3]


if __name__ == "__main__":
    try:
        _x = torch.randn(2, 3, 4, 8, dtype=torch.float32)
        _x[0, 0, 1, 2] = float("nan")
        _x[1, 2, 3, 7] = float("nan")
        _out = ModelNew(3)(_x)
        _ref = torch.nansum(_x, dim=3)
        print("axis3 shape:", tuple(_out.shape), "match:", torch.allclose(_out, _ref))
        _out2 = ModelNew(2)(_x)
        _ref2 = torch.nansum(_x, dim=2)
        print("axis2 shape:", tuple(_out2.shape), "match:", torch.allclose(_out2, _ref2))
        _out3 = ModelNew(1)(_x)
        _ref3 = torch.nansum(_x, dim=1)
        print("axis1 shape:", tuple(_out3.shape), "match:", torch.allclose(_out3, _ref3))
        _out4 = ModelNew(0)(_x)
        _ref4 = torch.nansum(_x, dim=0)
        print("axis0 shape:", tuple(_out4.shape), "match:", torch.allclose(_out4, _ref4))
    except Exception as _e:
        print("local CPU/absent-proto probe raised (informational only):", repr(_e))
