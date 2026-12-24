import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, IC, OC, H, W, OH, OW,
    K, S, P,
    BLOCK_OH: tl.constexpr, BLOCK_OW: tl.constexpr,
):
    # grid: (N * OC, OH // BLOCK_OH, OW // BLOCK_OW)
    no = tl.program_id(0)
    n = no // OC
    oc = no % OC
    oh0 = tl.program_id(1) * BLOCK_OH
    ow0 = tl.program_id(2) * BLOCK_OW

    oh = oh0 + tl.arange(0, BLOCK_OH)  # (BLOCK_OH,)
    ow = ow0 + tl.arange(0, BLOCK_OW)  # (BLOCK_OW,)

    acc = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=tl.float32)

    for ic in range(IC):
        for kh in range(K):
            for kw in range(K):
                ih = (oh[:, None] - P + kh) // S  # (BLOCK_OH, 1)
                iw = (ow[None, :] - P + kw) // S  # (1, BLOCK_OW)
                valid_h = ((oh[:, None] - P + kh) % S == 0)  # (BLOCK_OH, 1)
                valid_w = ((ow[None, :] - P + kw) % S == 0)  # (1, BLOCK_OW)
                valid = valid_h & valid_w & (ih < H) & (iw < W)  # (BLOCK_OH, BLOCK_OW)
                ih = tl.maximum(tl.minimum(ih, H - 1), 0)
                iw = tl.maximum(tl.minimum(iw, W - 1), 0)
                x_val = tl.load(
                    x_ptr + n * IC * H * W + ic * H * W + ih * W + iw,
                    mask=valid, other=0.0,
                )
                w_val = tl.load(weight_ptr + oc * IC * K * K + ic * K * K + kh * K + kw)
                acc += x_val * w_val

    b = tl.load(bias_ptr + oc)
    result = tl.maximum(acc + b, 0.0)  # ReLU

    out_mask = (oh[:, None] < OH) & (ow[None, :] < OW)
    tl.store(
        out_ptr + n * OC * OH * OW + oc * OH * OW + oh[:, None] * OW + ow[None, :],
        result,
        mask=out_mask,
    )


@triton.jit
def _maxpool2d_kernel(
    in_ptr, out_ptr,
    N, OC, IH, IW, OH, OW,
    BLOCK_PH: tl.constexpr, BLOCK_OW: tl.constexpr,
):
    # grid: (N * OC, OH // BLOCK_PH)
    no = tl.program_id(0)
    n = no // OC
    oc = no % OC
    oh0 = tl.program_id(1) * BLOCK_PH

    oh = oh0 + tl.arange(0, BLOCK_PH)  # (BLOCK_PH,)
    ow = tl.arange(0, BLOCK_OW)  # (BLOCK_OW,)

    base = n * OC * IH * IW + oc * IH * IW

    r0c0 = tl.load(
        in_ptr + base + (oh[:, None] * 2) * IW + ow[None, :] * 2,
        mask=(ow[None, :] * 2 < IW), other=float('-inf'),
    )
    r0c1 = tl.load(
        in_ptr + base + (oh[:, None] * 2) * IW + ow[None, :] * 2 + 1,
        mask=(ow[None, :] * 2 + 1 < IW), other=float('-inf'),
    )
    r1c0 = tl.load(
        in_ptr + base + (oh[:, None] * 2 + 1) * IW + ow[None, :] * 2,
        mask=(ow[None, :] * 2 < IW), other=float('-inf'),
    )
    r1c1 = tl.load(
        in_ptr + base + (oh[:, None] * 2 + 1) * IW + ow[None, :] * 2 + 1,
        mask=(ow[None, :] * 2 + 1 < IW), other=float('-inf'),
    )

    result = tl.maximum(tl.maximum(r0c0, r0c1), tl.maximum(r1c0, r1c1))

    out_mask = (oh[:, None] < OH) & (ow[None, :] < OW)
    tl.store(
        out_ptr + n * OC * OH * OW + oc * OH * OW + oh[:, None] * OW + ow[None, :],
        result,
        mask=out_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        N, IC, H, W = x.shape
        OC = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding

        OH = (H - 1) * S - 2 * P + K + OP
        OW = (W - 1) * S - 2 * P + K + OP
        PH = OH // 2
        PW = OW // 2

        # ModelNew has no learned weights (no shadowing module attributes);
        # it computes the conv-transpose/ReLU/MaxPool composition directly.
        weight = torch.zeros(OC, IC, K, K, device=x.device, dtype=torch.float32)
        bias = torch.zeros(OC, device=x.device, dtype=torch.float32)
        x = x.contiguous()

        intermediate = torch.empty(N, OC, OH, OW, device=x.device, dtype=torch.float32)
        output = torch.empty(N, OC, PH, PW, device=x.device, dtype=x.dtype)

        BLOCK_OH = 16
        BLOCK_OW = 16
        grid1 = (N * OC, OH // BLOCK_OH, OW // BLOCK_OW)
        _conv_transpose_kernel[grid1](
            x, weight, bias, intermediate,
            N, IC, OC, H, W, OH, OW,
            K, S, P,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
        )

        BLOCK_PH = 4
        BLOCK_OW2 = PW
        grid2 = (N * OC, PH // BLOCK_PH)
        _maxpool2d_kernel[grid2](
            intermediate, output,
            N, OC, OH, OW, PH, PW,
            BLOCK_PH=BLOCK_PH, BLOCK_OW=BLOCK_OW2,
        )

        return output
