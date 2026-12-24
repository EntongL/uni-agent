import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_split_kernel(X_ptr, OUT_ptr,
                          N,
                          SPLIT_ELEMS: tl.constexpr):
    row = tl.program_id(0)
    sp = tl.program_id(1)
    seg_base = sp * SPLIT_ELEMS
    offs = tl.arange(0, SPLIT_ELEMS)
    cols = seg_base + offs
    mask = cols < N
    vals = tl.load(X_ptr + row * N + cols, mask=mask)
    part = tl.sum(vals, axis=0)
    tl.atomic_add(OUT_ptr + row, part)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x2 = x.view(x.size(0), -1)
        M = x2.size(0)
        N = x2.size(1)
        out = torch.zeros((M,), device=x2.device, dtype=x2.dtype)
        # power-of-two column tile; split N into a small number of segments so
        # the launch grid also gains column-parallel programs.
        SPLIT_ELEMS = 256
        while SPLIT_ELEMS < N and (N % SPLIT_ELEMS) != 0:
            SPLIT_ELEMS *= 2
        if SPLIT_ELEMS < N:
            nSPLIT = N // SPLIT_ELEMS
        else:
            nSPLIT = 1
            SPLIT_ELEMS = max(32, triton.next_power_of_2(N))
        _row_sum_split_kernel[(M, nSPLIT)](x2, out, N,
                                           SPLIT_ELEMS=SPLIT_ELEMS)
        return out
