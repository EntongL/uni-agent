import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_transpose_kernel(
    x_ptr, out_ptr,
    N, C, T,
    Cout,
    ks, st, pd,
    BLOCK_T: tl.constexpr,
):
    # program handles one (n, ko) and a tile of T positions
    pid_n = tl.program_id(0)
    pid_ko = tl.program_id(1)

    t_start = tl.program_id(2) * BLOCK_T
    offs_t = t_start + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T

    # for this (n, ko), source channel index base
    cbase = pid_ko * st - pd  # int scalar
    acc = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)
    for j in tl.static_range(ks):
        cidx = cbase + j
        valid_c = (cidx >= 0) & (cidx < C)
        if valid_c:
            # load x[n, cidx, t] for the T tile
            ptrs = x_ptr + (pid_n * C + cidx) * T + offs_t
            vals = tl.load(ptrs, mask=t_mask, other=0.0)
            acc += vals
    acc = acc / ks

    # out[n, ko, t]
    optrs = out_ptr + (pid_n * Cout + pid_ko) * T + offs_t
    tl.store(optrs, acc, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.C = int(in_channels)
        self.ks = int(kernel_size)
        self.st = int(stride)
        self.pd = int(padding)
        # Cout computed from pooling over the C dim of [N, T, C]
        self.Cout = (self.C + 2 * self.pd - self.ks) // self.st + 1

    def forward(self, x):
        N, C, T = x.shape
        C = C  # equals self.C
        Cout = (C + 2 * self.pd - self.ks) // self.st + 1
        out = torch.empty((N, Cout, T), dtype=x.dtype, device=x.device)

        BLOCK_T = 32
        nt = triton.cdiv(T, BLOCK_T)
        grid = (N, Cout, nt)
        _avgpool_transpose_kernel[grid](
            x, out,
            N, C, T,
            Cout,
            self.ks, self.st, self.pd,
            BLOCK_T=BLOCK_T,
        )
        return out
