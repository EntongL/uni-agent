import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(X, Out, N, C, H, W, NOUT, COUT, HOUT, WOUT, PV, BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)

    in_n = N - 1 - pid_n
    in_c = C - 1 - pid_c
    in_h = pid_h - 2
    base_in = ((in_n * C + in_c) * H + in_h) * W
    base_out = (((pid_n * COUT + pid_c) * HOUT + pid_h) * WOUT)
    h_valid = (in_h >= 0) & (in_h < H)

    for w0 in tl.range(0, WOUT, BLOCK_SIZE):
        offs_w = w0 + tl.arange(0, BLOCK_SIZE)
        in_w = offs_w - 2
        valid = h_valid & (in_w >= 0) & (in_w < W)
        mask = (offs_w < WOUT) & valid
        xptr = X + base_in + in_w
        vals = tl.load(xptr, mask=mask, other=0.0)
        vals = tl.where(valid, vals, PV)
        optr = Out + base_out + offs_w
        tl.store(optr, vals, mask=(offs_w < WOUT))


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        NOUT = N + 4
        COUT = C + 4
        HOUT = H + 4
        WOUT = W + 4
        out = torch.empty((NOUT, COUT, HOUT, WOUT), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (NOUT, COUT, HOUT)
        _pad_flip_kernel[grid](x, out, N, C, H, W, NOUT, COUT, HOUT, WOUT, self.pv, BLOCK_SIZE=BLOCK_SIZE)
        return out
