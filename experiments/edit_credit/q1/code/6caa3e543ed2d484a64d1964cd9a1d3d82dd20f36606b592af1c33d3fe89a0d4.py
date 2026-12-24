import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sp_conv1d_kernel(
    x_ptr, w_ptr, cb_ptr, bias_ptr, sp_ptr, out_ptr,
    width: tl.constexpr, oc: tl.constexpr,
    IC: tl.constexpr, OC: tl.constexpr, K: tl.constexpr,
    B: tl.constexpr, BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    base = b * IC * width
    for ic in tl.range(0, IC):
        w_off = tl.arange(0, BLOCK_W)
        cols = w_off  # full width [0, width); width is constexpr-multiple of BLOCK_W
        xv = tl.load(x_ptr + base + ic * width + cols)
        e = tl.exp(-xv)
        t = tl.log(1.0 + e)
        sp = tl.where(xv > 0, xv + t, t)
        tl.store(sp_ptr + base + ic * width + cols, sp)
    # out[b, oc, o] = sum_{k,ic} sp[b, ic, o+k] * w[oc, ic, k] + cb[oc] + bias[oc]
    ow = tl.arange(0, BLOCK_W)
    omask = ow < width - K + 1
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for ic in tl.range(0, IC):
        for k in tl.range(0, K):
            cols = ow + k
            sv = tl.load(sp_ptr + base + ic * width + cols, mask=cols < width, other=0.0)
            wv = tl.load(w_ptr + oc * IC * K + ic * K + k)
            acc += sv * wv
    cb = tl.load(cb_ptr + oc)
    mb = tl.load(bias_ptr + oc)
    tl.store(out_ptr + b * OC * (width - K + 1) + oc * (width - K + 1) + ow,
             acc + cb + mb, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self._ic = in_channels
        self._oc = out_channels
        self._k = kernel_size

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = torch.stack(x, dim=0)
        x = x.contiguous()
        dev = x.device
        B = x.shape[0]
        IC = self._ic
        OC = self._oc
        K = self._k
        W = x.shape[2]
        ow = W - K + 1
        sp = torch.empty((B, IC, W), device=dev, dtype=torch.float32)
        out = torch.empty((B, OC, ow), device=dev, dtype=torch.float32)
        _sp_conv1d_kernel[(B, OC)](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, sp, out,
            width=W, oc=OC, IC=IC, OC=OC, K=K, B=B, BLOCK_W=256,
        )
        return out
