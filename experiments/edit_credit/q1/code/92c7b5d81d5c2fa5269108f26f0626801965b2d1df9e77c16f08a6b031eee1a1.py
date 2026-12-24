import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_avgpool1d_kernel(Xp, Op,
                           IC, Lin, Lout,
                           KS, STRIDE, PAD,
                           BLOCK_LIN: tl.constexpr,
                           BLOCK_OUT: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    base = Xp + pid_b * IC * Lin + pid_c * Lin
    obase = Op + pid_b * IC * Lout + pid_c * Lout

    offs_o = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    mask_o = offs_o < Lout

    # window start in input for each output position
    win_start = offs_o * STRIDE - PAD  # shape [BLOCK_OUT]

    # iterate over kernel taps
    acc = tl.zeros((BLOCK_OUT,), dtype=Xp.dtype.element_ty)
    cnt = tl.zeros((BLOCK_OUT,), dtype=tl.int32)

    for k in tl.static_range(KS):
        # input index for tap k
        idx = win_start[:, None] + k  # [BLOCK_OUT, 1]
        # valid input range: 0 <= idx < Lin ; non-pad: idx >= 0 and idx < Lin
        valid = (idx >= 0) & (idx < Lin) & mask_o[:, None]
        # gather values
        vv = tl.load(base + idx, mask=valid, other=0.0)
        # sign
        sgn = tl.where(vv > 0, 1.0, tl.where(vv < 0, -1.0, 0.0)).to(Xp.dtype.element_ty)
        acc += tl.sum(tl.where(valid, sgn, 0.0), 1)
        cnt += tl.sum(tl.where(valid, 1, 0), 1).to(tl.int32)

    # avoid div by zero
    cnt_f = cnt.to(Xp.dtype.element_ty)
    cnt_safe = tl.where(cnt_f == 0, 1, cnt_f)
    res = acc / cnt_safe

    tl.store(obase + offs_o, res, mask=mask_o)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        x = x.contiguous()
        B, C, Lin = x.shape
        KS = self.kernel_size
        STRIDE = self.stride
        PAD = self.padding
        Lout = (Lin + 2 * PAD - KS) // STRIDE + 1

        out = torch.empty((B, C, Lout), device=x.device, dtype=x.dtype)

        BLOCK_OUT = 32
        grid = (B, C, triton.cdiv(Lout, BLOCK_OUT))
        _sign_avgpool1d_kernel[grid](
            x, out,
            C, Lin, Lout,
            KS, STRIDE, PAD,
            BLOCK_LIN=KS,
            BLOCK_OUT=BLOCK_OUT,
        )
        return out
