import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# MaxPool2d(kernel_size=(KH,KW), stride=(KH,KW), no pad) fused with
# LeakyReLU(negative_slope=0.01) and ELU(alpha=1.0).
#
# out[n,c,oh,ow] = elu(leakyrelu( max_{kh in [0,KH), kw in [0,KW)}
#                              x[n,c, oh*KH+kh, ow*KW+kw] ))
# OH = (H-KH)//KH + 1 ; OW = (W-KW)//KW + 1
@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, y_ptr,
    N, C, H, W, OH, OW,
    KH: tl.constexpr, KW: tl.constexpr,
    OHB: tl.constexpr, OWB: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_tile = tl.program_id(1)

    pid_n = pid_nc // C
    pid_c = pid_nc % C

    x_base = x_ptr + pid_n * C * H * W + pid_c * H * W
    y_base = y_ptr + pid_n * C * OH * OW + pid_c * OH * OW

    # Each program owns one contiguous tile of (OHB, OWB) rows in the OH dim,
    # and loops over the OW tiles to keep the grid bounded.
    oh0 = pid_tile * OHB
    ow_tiles = tl.cdiv(OW, OWB)

    for it in range(ow_tiles):
        ow0 = it * OWB

        ohg = tl.arange(0, OHB)[:, None]
        owg = tl.arange(0, OWB)[None, :]

        ohv = oh0 + ohg
        owv = ow0 + owg
        valid = (ohv < OH) & (owv < OW)

        # max over the (KH, KW) window, reduced over kh and kw
        cur_max = tl.full((OHB, OWB), float('-inf'), dtype=tl.float32)
        for kh in tl.static_range(KH):
            ih = ohv * KH + kh
            for kw in tl.static_range(KW):
                iw = owv * KW + kw
                load_mask = (ih < H) & (iw < W) & valid
                val = tl.load(x_base + ih * W + iw, mask=load_mask, other=float('-inf'))
                cur_max = tl.maximum(cur_max, val)

        y = tl.where(cur_max > 0, cur_max, 0.01 * cur_max)
        yelu = tl.where(y > 0, y, tl.exp(y) - 1.0)

        tl.store(y_base + ohv * OW + owv, yelu.to(y_ptr.dtype.element_ty), mask=valid)


def _launch(x, kernel_size, num_warps=4):
    x = x.contiguous()
    N, C, H, W = x.shape
    if isinstance(kernel_size, (tuple, list)):
        KH, KW = int(kernel_size[0]), int(kernel_size[1])
    else:
        KH = KW = int(kernel_size)
    OH = (H - KH) // KH + 1
    OW = (W - KW) // KW + 1
    y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

    # spatial tile sizes chosen to bound the grid; loop over OW tiles inside.
    OHB = 16
    OWB = 32
    grid = (N * C, triton.cdiv(OH, OHB))
    _maxpool_leakyrelu_elu_kernel[grid](
        x, y, N, C, H, W, OH, OW,
        KH=KH, KW=KW, OHB=OHB, OWB=OWB,
        num_warps=num_warps,
    )
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.maxpool2d = nn.MaxPool2d(kernel_size)
        self.leakyrelu = nn.LeakyReLU()
        if isinstance(kernel_size, (tuple, list)):
            self._kh = int(kernel_size[0])
            self._kw = int(kernel_size[1])
        else:
            self._kh = int(kernel_size)
            self._kw = int(kernel_size)

    def forward(self, x):
        return _launch(x, (self._kh, self._kw))


if __name__ == "__main__":
    torch.manual_seed(0)
    N, C, H, W = 16, 3, 256, 256
    ks = (3, 5)
    x = torch.randn(N, C, H, W)
    m = ModelNew(C, 64, ks)
    out = m(x)
    ref = F.elu(F.leaky_relu(F.max_pool2d(x, ks)))
    print("out shape", tuple(out.shape), "ref shape", tuple(ref.shape))
    print("allclose", torch.allclose(out, ref), "maxdiff", (out - ref).abs().max().item())
