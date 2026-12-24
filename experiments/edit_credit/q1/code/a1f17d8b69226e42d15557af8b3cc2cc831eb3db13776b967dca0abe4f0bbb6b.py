import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_leakyrelu_elu_kernel(
    x_ptr, y_ptr,
    N, C, H, W, OH, OW,
    KH: tl.constexpr, KW: tl.constexpr,
    OHB: tl.constexpr, OWB: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    pid_n = pid_nc // C
    pid_c = pid_nc % C

    oh0 = pid_h * OHB
    ow0 = pid_w * OWB

    ohg = tl.arange(0, OHB)[:, None]
    owg = tl.arange(0, OWB)[None, :]

    base = x_ptr + pid_n * C * H * W + pid_c * H * W
    ybase = y_ptr + pid_n * C * H * W + pid_c * H * W

    cur_max = tl.full((OHB, OWB), float('-inf'), dtype=tl.float32)

    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            ih = (oh0 + ohg) * KH + kh
            iw = (ow0 + owg) * KW + kw
            val = tl.load(base + ih * W + iw)
            cur_max = tl.maximum(cur_max, val)

    y = tl.where(cur_max > 0, cur_max, 0.01 * cur_max)
    yelu = tl.where(y > 0, y, tl.exp(y) - 1.0)

    ohv = oh0 + ohg
    owv = ow0 + owg
    mask = (ohv < OH) & (owv < OW)
    tl.store(ybase + ohv * W + owv, yelu.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.maxpool2d = nn.MaxPool2d(kernel_size)
        self.leakyrelu = nn.LeakyReLU()

    def forward(self, x):
        N, C, H, W = x.shape
        _ks = self.maxpool2d.kernel_size
        if isinstance(_ks, (tuple, list)):
            KH = int(_ks[0])
            KW = int(_ks[1])
        else:
            KH = int(_ks)
            KW = int(_ks)
        OH = (H - KH) // KH + 1
        OW = (W - KW) // KW + 1

        y = torch.empty_like(x, dtype=torch.float32)

        OHB = 4
        OWB = 4

        grid = (N * C, (OH + OHB - 1) // OHB, (OW + OWB - 1) // OWB)
        _maxpool2d_leakyrelu_elu_kernel[grid](
            x, y, N, C, H, W, OH, OW,
            KH=KH, KW=KW, OHB=OHB, OWB=OWB,
        )
        return y.to(x.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    batch_size = 16
    in_channels = 3
    out_channels = 64
    kernel_size = (3, 5)
    width = 256
    height = 256
    x = torch.randn(batch_size, in_channels, height, width)

    import torch.nn.functional as F
    ref = nn.MaxPool2d(kernel_size)(x)
    ref = nn.LeakyReLU()(ref)
    ref = F.elu(ref)

    m = ModelNew(in_channels, out_channels, kernel_size)
    out = m(x)
    print("max abs err", (out - ref).abs().max().item())
    print("shapes", tuple(out.shape), tuple(ref.shape))
