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

        acc = 0.0
        for ci in range(C):
            xbase = x_ptr + b * C * M * N + ci * M * N
            for dy in range(K):
                for dx in range(K):
                    wbase = w_ptr + ci * K * K + dy * K + dx
                    for i in range(0, K, 2):
                        ih = ph + i + dy - PAD
                        iw = pw + i + dx - PAD
                        if (ih >= 0) & (ih < M) & (iw >= 0) & (iw < N):
                            a = tl.load(xbase + ih * N + iw)
                            wv = tl.load(wbase + i * K)
                            acc += a * wv
                        else:
                            wv = tl.load(wbase + i * K)
                            acc += 0.0 * wv

        bias = tl.load(b_ptr)
        val = acc + bias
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
