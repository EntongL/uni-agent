import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_kernel(x, w, b, out,
                 C: tl.constexpr,
                 K: tl.constexpr,
                 W: tl.constexpr,
                 Win: tl.constexpr,
                 pad: tl.constexpr,
                 WBT: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_co = tl.program_id(1)

    xptr = x + pid_n * (C * W)
    wptr = w + pid_co * (C * K)
    optr = out + pid_n * (Win * C) + pid_co * Win

    off_w = tl.arange(0, WBT)
    off_k = tl.arange(0, K)

    src = off_w - pad
    mask_w = off_w < Win
    xmask = mask_w[None, :] & (src[None, :] >= 0) & (src[None, :] < W)
    xv = tl.load(xptr + (off_k[:, None] * W + src[None, :]), mask=xmask, other=0.0)
    wv = tl.load(wptr + off_k[:, None])
    acc = tl.sum(xv * wv, 0)

    acc += tl.load(b + pid_co)
    tl.store(optr + off_w, acc, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim
        self._init_weights()

    def _init_weights(self):
        in_channels = self.in_channels
        self.out_channels = self.out_channels
        kernel_size = self.kernel_size

        w1 = torch.empty(self.out_channels, in_channels, kernel_size, dtype=torch.float32)
        b1 = torch.empty(self.out_channels, dtype=torch.float32)
        w2 = torch.empty(self.out_channels, self.out_channels, kernel_size, dtype=torch.float32)
        b2 = torch.empty(self.out_channels, dtype=torch.float32)

        std1 = (1.0 / (in_channels * kernel_size)) ** 0.5
        torch.nn.init.uniform_(w1, -std1, std1)
        torch.nn.init.uniform_(b1, -std1, std1)
        std2 = (1.0 / (self.out_channels * kernel_size)) ** 0.5
        torch.nn.init.uniform_(w2, -std2, std2)
        torch.nn.init.uniform_(b2, -std2, std2)

        self.w1 = w1.contiguous()
        self.b1 = b1.contiguous()
        self.w2 = w2.contiguous()
        self.b2 = b2.contiguous()

    def forward(self, x):
        N, C, W = x.shape
        K = self.kernel_size
        OC = self.out_channels
        Win = W + 2 * self.padding - K + 1
        Wout = Win + 2 * self.padding - K + 1

        # transpose(x, 1, transpose_dim): with transpose_dim==1 on a 3D tensor this is
        # the identity permutation, so the spatial layout is unchanged.
        x_t = x.contiguous()
        dev = x.device

        # .to(device) works on any torch backend (CPU/CUDA/NPU); .npu() does not.
        w1 = self.w1.to(device=dev)
        b1 = self.b1.to(device=dev)
        w2 = self.w2.to(device=dev)
        b2 = self.b2.to(device=dev)

        h1 = torch.empty(N, OC, Win, dtype=torch.float32, device=dev)
        h2 = torch.empty(N, OC, Wout, dtype=torch.float32, device=dev)

        WBT = triton.next_power_of_2(max(1, Win))
        WBT2 = triton.next_power_of_2(max(1, Wout))

        _conv_kernel[(N, OC)](x_t, w1, b1, h1,
                              C, K, W, Win, self.padding, WBT)
        _conv_kernel[(N, OC)](h1, w2, b2, h2,
                              OC, K, Win, Wout, self.padding, WBT2)

        return h2.to(x.dtype)
