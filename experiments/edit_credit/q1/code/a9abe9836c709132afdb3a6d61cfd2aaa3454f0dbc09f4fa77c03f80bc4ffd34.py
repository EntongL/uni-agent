import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_maxpool_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, M, N, C,
    K: tl.constexpr, S: tl.constexpr, PAD: tl.constexpr,
    out_c_stride, out_h_stride, out_w_stride,
    NUM_CELLS,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for cell in tl.range(pid, NUM_CELLS, nprog):
        n = cell % N
        m = (cell // N) % M
        b = cell // (N * M)

        # maxpool cell coords
        py = n // 2
        px = n % 2
        ph = py * S
        pw = px * S

        # convTranspose: out_pos = S*in + (K-1) - PAD + i  =>  in = (out_pos - i - (K-1) + PAD) / S
        acc = tl.zeros((C, K, K), dtype=tl.float32)
        for ci in range(C):
            xbase = x_ptr + b * C * M * N + ci * M * N
            for dy in range(K):
                for dx in range(K):
                    wbase = w_ptr + ci * K * K + dy * K + dx
                    for i in range(K):
                        nh = ph - i - (K - 1) + PAD
                        nw = pw - i - (K - 1) + PAD
                        mh = (nh >= 0) & (nh < M) & (nh % S == 0)
                        mw = (nw >= 0) & (nw < N) & (nw % S == 0)
                        mask = mh & mw
                        ih = nh // S
                        iw = nw // S
                        xv = tl.load(xbase + ih * N + iw, mask=mask, other=0.0)
                        wv = tl.load(wbase + i * K)
                        acc += tl.where(mask, xv * wv, 0.0)

        val = tl.sum(acc)
        val += tl.load(b_ptr)
        val = tl.maximum(val, 0.0)  # ReLU

        obase = out_ptr + b * out_c_stride + m * out_h_stride
        o00 = tl.load(obase + n)
        o01 = tl.load(obase + n + 1)
        o10 = tl.load(obase + out_w_stride + n)
        o11 = tl.load(obase + out_w_stride + n + 1)
        mx = tl.maximum(tl.maximum(o00, o01), tl.maximum(o10, o11))
        mx = tl.maximum(mx, val)
        tl.store(obase + n, mx)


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
        B, C, H, W = x.shape
        M = H * 2 + 1
        N = W * 2 + 1
        K = self.deconv.kernel_size[0]
        S = self.deconv.stride[0]
        PAD = self.deconv.padding[0]

        out = torch.empty((B, self.deconv.out_channels, M // 2, N // 2),
                          dtype=x.dtype, device=x.device)
        w = self.deconv.weight.data.contiguous()
        b = self.deconv.bias.data.contiguous()

        num_cells = B * (M // 2) * (N // 2)
        grid = (256,)
        _deconv_relu_maxpool_kernel[grid](
            x, w, b, out,
            B, M, N, C,
            K, S, PAD,
            (M // 2) * (N // 2), (N // 2), 1,
            num_cells,
        )
        return out
