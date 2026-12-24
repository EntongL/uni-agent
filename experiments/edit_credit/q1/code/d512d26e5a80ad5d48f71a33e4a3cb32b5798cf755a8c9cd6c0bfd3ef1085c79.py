import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(X, Out,
                     N, C, L, Lout,
                     KS, STRIDE, P,
                     BLOCK_L: tl.constexpr,
                     BLOCK_KS: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_lo = tl.program_id(2)

    # base pointer for this (n, c) slice
    base = X + (pid_n * C + pid_c) * L

    # output position in lout dimension
    lo = pid_lo

    # window start in input
    win_start = lo * STRIDE

    # load kernel window elements: positions win_start + [0, KS)
    ks_offsets = tl.arange(0, BLOCK_KS)
    mask_ks = ks_offsets < KS
    in_pos = win_start + ks_offsets
    mask_in = mask_ks & (in_pos < L)

    x_vals = tl.load(base + in_pos, mask=mask_in, other=0.0)

    # compute |x|^p sum
    abs_x = tl.abs(x_vals)
    # power via exp(p * log(abs_x)) for general p, but for p=2 just x*x
    # Use tl.where for p==2 fast path
    if P == 2:
        powered = x_vals * x_vals
    elif P == 1:
        powered = abs_x
    else:
        powered = tl.exp(P * tl.log(abs_x + 1e-38))

    sum_p = tl.sum(tl.where(mask_in, powered, 0.0), axis=0)

    # result = sum_p ^ (1/p)
    if P == 2:
        result = tl.sqrt(sum_p)
    elif P == 1:
        result = sum_p
    else:
        result = tl.exp(tl.log(sum_p + 1e-38) / P)

    out_base = Out + (pid_n * C + pid_c) * Lout
    tl.store(out_base + lo, result)


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.norm_type = norm_type
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        N, C, L = x.shape
        KS = self.kernel_size
        STRIDE = self.stride
        P = self.norm_type
        Lout = (L - KS) // STRIDE + 1

        out = torch.empty((N, C, Lout), dtype=x.dtype, device=x.device)

        # next power of 2 for kernel_size
        BLOCK_KS = triton.next_power_of_2(KS)

        grid = (N, C, Lout)
        _lppool1d_kernel[grid](
            x, out,
            N, C, L, Lout,
            KS, STRIDE, P,
            BLOCK_L=1,
            BLOCK_KS=BLOCK_KS,
        )
        return out
