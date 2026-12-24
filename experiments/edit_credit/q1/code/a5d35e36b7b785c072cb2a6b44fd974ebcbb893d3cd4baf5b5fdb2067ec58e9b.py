import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_interleave_relu_gather(OUT, X,
                                R, in_N, total_out,
                                BLOCK: tl.constexpr):
    # flat gather over output elements. Each output element at flat index g
    # sits at out_row = g // in_N, col = g % in_N.
    # source input row = out_row // R ; src flat = (out_row//R)*in_N + col
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_out

    out_row = offs // in_N
    col = offs - out_row * in_N
    src_row = out_row // R
    src_flat = src_row * in_N + col

    val = tl.load(X + src_flat, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)
    tl.store(OUT + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = int(repeat_times)

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_times
        in_M, in_N = x.shape
        out_M = in_M * R
        total_out = out_M * in_N
        out = torch.empty((out_M, in_N), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        nprog = triton.cdiv(total_out, BLOCK)
        # keep grid <= 65535
        while nprog > 65535:
            BLOCK *= 2
            nprog = triton.cdiv(total_out, BLOCK)

        _rep_interleave_relu_gather[(nprog,)](
            out, x, R, in_N, total_out, BLOCK=BLOCK,
        )
        return out
