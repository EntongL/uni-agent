import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(X, W, Bias, Out, N_ROWS, N_IN: tl.constexpr, N_OUT, BN: tl.constexpr):
    # X: [N_ROWS, N_IN]; W: [N_OUT, N_IN]; Out: [N_ROWS, N_OUT]
    pid = tl.program_id(0)
    nout_blocks = N_OUT // BN
    row = pid // nout_blocks
    jcol = (pid % nout_blocks) * BN

    in_off = tl.arange(0, N_IN)
    xv = tl.load(X + row * N_IN + in_off)
    xv = xv - tl.max(xv, 0)
    exv = tl.exp(xv)
    exv = exv / tl.sum(exv, 0)
    exv = tl.maximum(exv, 0.0)  # clamp min=0
    s_row = exv  # [N_IN]

    j_off = jcol + tl.arange(0, BN)
    w_tile = tl.load(W + j_off[None, :] * N_IN + in_off[:, None])  # [N_IN, BN]
    res = tl.sum(s_row[:, None] * w_tile, 0) + tl.load(Bias + j_off)
    tl.store(Out + row * N_OUT + j_off, res)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_out = self.fc.out_features
        out = torch.empty((n_rows, n_out), device=x.device, dtype=x.dtype)
        BN = 128
        nout_blocks = n_out // BN
        grid = (n_rows * nout_blocks,)
        _kernel[grid](x, self.fc.weight, self.fc.bias, out, n_rows, 1024, n_out, BN, num_warps=8)
        return out
