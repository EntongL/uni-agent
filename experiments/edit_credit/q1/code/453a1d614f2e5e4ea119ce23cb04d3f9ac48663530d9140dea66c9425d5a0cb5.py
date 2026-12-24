import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    x_ptr, out_ptr,
    C, H, W, Hout, Wout,
    KH: tl.constexpr, KW: tl.constexpr,
    BM: tl.constexpr,
):
    # x : [B, C, H, W] contiguous.  out : [B, C, Hout, Wout] contiguous.
    #
    # MaxPool2d (no stride / padding / dilation) output element
    #   out[b, c, i, j] = max_{(kh,kw) in [0,KH)x[0,KW)} x[b, c, i*KH+kh, j*KW+kw]
    # then LeakyReLU(0.01) then Elu(1.0).
    #
    # pid0 -> (i, j) spatial output cell; pid1 -> channel c.
    # The receptive field is a contiguous KH*KW block of W values
    #   base[b,c] = (b*C + c)*H*W + (i*KH*W + j*KW)
    #   field = base[b,c] + arange(0, KH*KW)
    # because each kh-row occupies W consecutive values and kw fills its row,
    # so the whole 3x5 patch is one contiguous span.  BM lanes cover batch b,
    # so every lane reads C-contiguous values (coalesced).
    i = tl.program_id(0) // Wout
    j = tl.program_id(0) % Wout
    c = tl.program_id(1)

    bvec = tl.arange(0, BM)
    bmask = bvec < tl.num_programs(1)
    cbmask = (c < C) & bmask

    P: tl.constexpr = KH * KW
    HW = H * W

    # base offset (element units) for each lane's receptive field.
    base = (bvec * C + c) * HW + (i * KH * W + j * KW)
    off = tl.arange(0, P)
    v = tl.load(x_ptr + base[:, None] + off[None, :],
                mask=cbmask[:, None], other=float('-inf'))
    mx = tl.max(v, 1)  # [BM]

    lr = tl.where(mx > 0.0, mx, 0.01 * mx)          # LeakyReLU
    elu = tl.where(lr > 0.0, lr, tl.exp(lr) - 1.0)  # Elu

    dst = out_ptr + (bvec * C + c) * (Hout * Wout) + (i * Wout + j)
    tl.store(dst, elu, mask=cbmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C, H, W = x.shape
        if isinstance(self.kernel_size, (tuple, list)):
            KH = int(self.kernel_size[0])
            KW = int(self.kernel_size[1])
        else:
            KH = int(self.kernel_size)
            KW = int(self.kernel_size)

        Hout = (H - KH) // KH + 1
        Wout = (W - KW) // KW + 1

        if Hout < 1 or Wout < 1 or B < 1 or C < 1:
            return F.relu(x)

        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BM = triton.next_power_of_2(B)
        _maxpool_leaky_elu_kernel[(Hout * Wout, C)](
            x, out, C, H, W, Hout, Wout,
            KH=KH, KW=KW, BM=BM,
        )
        return out
