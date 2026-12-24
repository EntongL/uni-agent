import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_transpose_kernel(
    x_ptr, out_ptr,
    N, C, T, Cout, ks, st, pd,
    BLOCK_T: tl.constexpr,
    PAD_J: tl.constexpr,   # power-of-two width >= ks, for the tap window vector
):
    # program handles one (n, ko) and a tile of T positions.
    # out[n, ko, t] = (1/ks) * sum_{j=0}^{ks-1} valid(x[n, ko*st - pd + j, t])
    pid_n = tl.program_id(0)
    pid_ko = tl.program_id(1)

    t_start = tl.program_id(2) * BLOCK_T
    offs_t = t_start + tl.arange(0, BLOCK_T)          # [BT]
    t_mask = offs_t < T

    cbase = pid_ko * st - pd                          # int scalar (runtime)
    offs_j = tl.arange(0, PAD_J)                      # [PJ]
    cj = cbase + offs_j                               # [PJ] source channel indices
    j_valid = (offs_j < ks) & (cj >= 0) & (cj < C)    # [PJ]

    # gather x[n, cj, offs_t] -> [PJ, BT]; rows=channel taps, cols=time
    ptrs2d = x_ptr + (pid_n * C + cj[:, None]) * T + offs_t[None, :]
    mask2d = j_valid[:, None] & t_mask[None, :]
    vals2d = tl.load(ptrs2d, mask=mask2d, other=0.0)  # [PJ, BT]
    acc = tl.sum(vals2d, axis=0) / ks                 # [BT]

    optrs = out_ptr + (pid_n * Cout + pid_ko) * T + offs_t
    tl.store(optrs, acc, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.ks = int(kernel_size)
        self.st = int(stride)
        self.pd = int(padding)

    def forward(self, x):
        N, C, T = x.shape
        ks, st, pd = self.ks, self.st, self.pd
        Cout = (C + 2 * pd - ks) // st + 1
        out = torch.empty((N, Cout, T), dtype=x.dtype, device=x.device)

        # ks is a positive pool kernel size, so its power-of-two pad width is direct.
        pad_j = int(triton.next_power_of_2(ks))

        BLOCK_T = 32
        nt = triton.cdiv(T, BLOCK_T)
        grid = (N, Cout, nt)
        _avgpool_transpose_kernel[grid](
            x, out,
            N, C, T, Cout, ks, st, pd,
            BLOCK_T=BLOCK_T,
            PAD_J=pad_j,
        )
        return out
