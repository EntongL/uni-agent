import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_flip1d_kernel(X, OUT, H, W, pv):
    # out[o][c][r][q] = x[N-1-o][c][H-1-(r-2)][W-1-(q-2)]  (inner core)
    #                 = pv                                   (outer 2-wide border)
    # r,c,q >= 2 ; r,c,q <= H+1,W+1  <=>  0 <= H-1-r, W-1-q < H,W  (all integer)
    pid_n = tl.program_id(0)   # output batch o  ->  x batch N-1-o
    pid_r = tl.program_id(1)   # output row r
    pid_q = tl.program_id(2)   # output col q
    N = tl.num_programs(0)

    b = N - 1 - pid_n
    r = pid_r
    q = pid_q

    r_in = (H - 1) - (r - 2)
    c_in = (W - 1) - (q - 2)

    in_ok = (r >= 2) & (r <= H + 1) & (q >= 2) & (q <= W + 1) & \
            (r_in >= 0) & (r_in < H) & (c_in >= 0) & (c_in < W)

    in_flat = ((b * H + r_in) * W) + c_in
    val = tl.load(X + in_flat, mask=in_ok, other=pv)

    out_flat = ((r * (W + 4)) + q) * 256
    tl.store(OUT + out_flat, val)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = float(padding_value)

    def forward(self, x):
        N, C, H, W = x.shape
        HOUT = H + 4
        WOUT = W + 4
        pv = float(self.pv)

        out = torch.empty((N, C, HOUT, WOUT), device=x.device, dtype=x.dtype)

        grid = (N, HOUT, WOUT)
        _pad2d_flip1d_kernel[grid](x, out, H, W, pv)
        return out
