import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_maxpool_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C,
    M, N,                       # deconv feature-map dims (H*2+1, W*2+1)
    OM, ON,                     # maxpool output dims (M//2, N//2)
    K: tl.constexpr,
    S: tl.constexpr,
    PAD: tl.constexpr,
    OOP: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    MH: tl.constexpr = M + 2 * PAD
    NH: tl.constexpr = N + 2 * PAD

    # fixed grid of 256 programs; loop tiles over (batch, output-channel) cells
    num_cells = B * C
    for cell in tl.range(pid, num_cells, nprog):
        b = cell // C
        oc = cell % C

        # x tile for this batch, (C, M, N) -> x[b, ci, h, w]
        xbase = x_ptr + b * C * M * N
        # weight for this output channel, (C, K, K) -> w[oc, ci, dy, dx]
        wbase = w_ptr + oc * C * K * K

        # accumulate full deconv output tile over padded (MH, NH) region
        acc = tl.zeros((MH, NH), dtype=tl.float32)
        for ci in tl.static_range(C):
            for dy in tl.static_range(K):
                for dx in tl.static_range(K):
                    wv = tl.load(wbase + ci * K * K + dy * K + dx)
                    xb = xbase + ci * M * N
                    for i in tl.static_range(K):
                        # deconv (stride S, pad PAD, output_padding OOP) mapping
                        h = i * S - PAD + dy
                        w = i * S - PAD + dx
                        valid = (h >= 0) & (h < M) & (w >= 0) & (w < N)
                        hrow = tl.where(valid, h, 0)
                        wcol = tl.where(valid, w, 0)
                        xrow = tl.load(xb + hrow * N + wcol, mask=valid, other=0.0)
                        acc += xrow[None, :] * wv

        biasv = tl.load(b_ptr + oc)
        acc += biasv
        acc = tl.maximum(acc, 0.0)  # ReLU

        # 2x2 maxpool (kernel 2, stride 2) over the (M, N) tile -> (OM, ON)
        obase = out_ptr + b * C * OM * ON + oc * OM * ON
        for py in tl.static_range(OM):
            for px in tl.static_range(ON):
                v00 = tl.load(acc, [2 * py + PAD, 2 * px + PAD])
                v01 = tl.load(acc, [2 * py + PAD, 2 * px + PAD + 1])
                v10 = tl.load(acc, [2 * py + PAD + 1, 2 * px + PAD])
                v11 = tl.load(acc, [2 * py + PAD + 1, 2 * px + PAD + 1])
                mx = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
                tl.store(obase + py * ON + px, mx)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )
        self.sequential = nn.Sequential(nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, x):
        x = x.contiguous()
        B, Cin, H, W = x.shape
        K = self.deconv.kernel_size[0]
        S = self.deconv.stride[0]
        PAD = self.deconv.padding[0]
        OOP = self.deconv.output_padding[0]
        Cout = self.deconv.out_channels

        M = H * S - 2 * PAD + K + OOP
        N = W * S - 2 * PAD + K + OOP
        OM = M // 2
        ON = N // 2

        out = torch.empty((B, Cout, OM, ON), dtype=x.dtype, device=x.device)
        w = self.deconv.weight.data.contiguous()
        b = self.deconv.bias.data.contiguous()

        grid = (256,)
        _deconv_relu_maxpool_kernel[grid](
            x, w, b, out,
            B, Cout,
            M, N, OM, ON,
            K, S, PAD, OOP,
        )
        return out
