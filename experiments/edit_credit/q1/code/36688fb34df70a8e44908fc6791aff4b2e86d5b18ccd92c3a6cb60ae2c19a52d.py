import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(X, Out,
                     N, C, L, Lout,
                     KS, STRIDE, P,
                     BLOCK_LO: tl.constexpr,
                     BLOCK_KS: tl.constexpr):
    pid_nc = tl.program_id(0)
    pid_lo_blk = tl.program_id(1)

    # each program handles BLOCK_LO consecutive output positions for one (n,c)
    lo_start = pid_lo_blk * BLOCK_LO
    lo_offsets = lo_start + tl.arange(0, BLOCK_LO)
    mask_lo = lo_offsets < Lout

    # window starts
    win_starts = lo_offsets * STRIDE  # shape [BLOCK_LO]

    # ks offsets
    ks_offsets = tl.arange(0, BLOCK_KS)  # shape [BLOCK_KS]
    mask_ks = ks_offsets < KS

    # in_pos: [BLOCK_LO, BLOCK_KS]
    in_pos = win_starts[:, None] + ks_offsets[None, :]
    mask_2d = mask_lo[:, None] & mask_ks[None, :] & (in_pos < L)

    # load: X + (nc * L) + in_pos
    base = X + pid_nc * L
    x_ptrs = base + in_pos
    x_vals = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    if P == 2:
        powered = x_vals * x_vals
    elif P == 1:
        powered = tl.abs(x_vals)
    else:
        powered = tl.exp(P * tl.log(tl.abs(x_vals) + 1e-38))

    sum_p = tl.sum(tl.where(mask_2d, powered, 0.0), axis=1)  # [BLOCK_LO]

    if P == 2:
        result = tl.sqrt(sum_p)
    elif P == 1:
        result = sum_p
    else:
        result = tl.exp(tl.log(sum_p + 1e-38) / P)

    out_ptrs = Out + pid_nc * Lout + lo_offsets
    tl.store(out_ptrs, result, mask=mask_lo)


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

        NC = N * C
        BLOCK_KS = triton.next_power_of_2(KS)

        # Choose BLOCK_LO to keep grid <= 65535
        # grid = (NC, cdiv(Lout, BLOCK_LO))
        # We want NC * cdiv(Lout, BLOCK_LO) <= 65535
        # NC = 4096, Lout = 127
        # cdiv(127, BLOCK_LO) * 4096 <= 65535
        # cdiv(127, BLOCK_LO) <= 16
        # BLOCK_LO >= cdiv(127, 16) = 8
        # Let's use BLOCK_LO = 16 -> cdiv(127,16)=8, grid=(4096, 8) = 32768
        BLOCK_LO = 16
        n_lo_blocks = triton.cdiv(Lout, BLOCK_LO)

        grid = (NC, n_lo_blocks)
        _lppool1d_kernel[grid](
            x, out,
            N, C, L, Lout,
            KS, STRIDE, P,
            BLOCK_LO=BLOCK_LO,
            BLOCK_KS=BLOCK_KS,
        )
        return out
