import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_maxpool_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B: tl.constexpr, C: tl.constexpr,
    M: tl.constexpr, N: tl.constexpr,
    OM: tl.constexpr, ON: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr,
    PAD: tl.constexpr, OOP: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # weight block for one (ci, dy, dx): the K x K input patch
    wdy = tl.arange(0, K)
    wdx = tl.arange(0, K)
    woff = wdy[:, None] * K + wdx[None, :]
    wmask = (wdy < K) & (wdx < K)

    num_cells = B * C
    for cell in tl.range(pid, num_cells, nprog):
        b = cell // C
        oc = cell % C

        xbase = x_ptr + b * C * M * N
        wbase = w_ptr + oc * C * K * K
        acc = tl.zeros((M, N), dtype=tl.float32)

        for ci in tl.static_range(C):
            xb = xbase + ci * M * N
            for i in tl.static_range(K):
                for j in tl.static_range(K):
                    # deconv (stride S, pad PAD, output_padding OOP):
                    #   mh = i*S - PAD + dy,  nw = j*S - PAD + dx
                    mh = i * S - PAD
                    nw = j * S - PAD
                    wv = tl.load(wbase + ci * K * K + woff, mask=wmask, other=0.0)
                    acc += wv * tl.load(xb + i * N + j)[None, :]

        acc += tl.load(b_ptr + oc)
        acc = tl.maximum(acc, 0.0)  # ReLU

        # 2x2 maxpool (kernel 2, stride 2) over (M, N) -> (OM, ON)
        obase = out_ptr + b * C * OM * ON + oc * OM * ON
        for py in tl.static_range(OM):
            for px in tl.static_range(ON):
                v00 = tl.load(acc, [2 * py, 2 * px])
                v01 = tl.load(acc, [2 * py, 2 * px + 1])
                v10 = tl.load(acc, [2 * py + 1, 2 * px])
                v11 = tl.load(acc, [2 * py + 1, 2 * px + 1])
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
