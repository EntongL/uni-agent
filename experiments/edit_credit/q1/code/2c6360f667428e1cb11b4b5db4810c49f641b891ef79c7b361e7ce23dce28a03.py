import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, Other, Out,
                     B, C, H, W,
                     SB, SC, SH, SW,
                     SB2, SH2, SW2,
                     OB, OH, OW,
                     BM: tl.constexpr, BN: tl.constexpr):
    # Exact tiling: BM | B, BN | H (both == 64 here).
    # Explicit strides read from tensor.stride() so the kernel is correct for
    # either NCHW-contiguous or NC(HW) channel-last physical layout.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)   # b
    offs_n = pid_n * BN + tl.arange(0, BN)   # h

    # x[b, c, h, w] = X + b*SB + c*SC + h*SH + w*SW
    base = (offs_m[:, None] * SB) + (offs_n[None, :] * SH)
    acc = tl.full((BM, BN), 1.0, tl.float32)
    for c in tl.range(0, C):
        ptrs = X + base + (c * SC) + tl.arange(0, W) * SW
        vals = tl.load(ptrs)
        acc = tl.sum(vals, 2)

    # other[0, h, w] = Other + h*SH2 + w*SW2
    obase = offs_n[:, None] * SH2 + tl.arange(0, W) * SW2
    other = tl.load(Other + obase)
    other_b = tl.broadcast_to(other[None, :], (BM, BN, W))

    xi = acc.to(tl.int64)
    oi = other_b.to(tl.int64)
    xo = (xi ^ oi).to(tl.float32)

    # out[b, 0, h, w] = Out + b*OB + h*OH + w*OW
    optrs = Out + (offs_m[:, None] * OB) + (offs_n[None, :] * OH) + tl.arange(0, W) * OW
    tl.store(optrs, xo)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))
        self._input_shape = input_shape
        self._other_shape = other_shape

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)
        sB, sC, sH, sW = x.stride()
        oB, oH, oW = out.stride()
        o2 = self.other.stride()
        o2H, o2W = o2[1], o2[2]

        BM = 16
        BN = 16
        grid = (B // BM, H // BN)
        _prod_xor_kernel[grid](x, self.other, out,
                               B, C, H, W,
                               sB, sC, sH, sW,
                               o2H, o2W,
                               oB, oH, oW,
                               BM, BN, num_warps=1)
        return out


if __name__ == "__main__":
    batch_size = 128
    input_shape = (batch_size, 3, 64, 64)
    other_shape = (1, 64, 64)

    ref = Model(input_shape, other_shape)
    new = ModelNew(input_shape, other_shape)
    new.other = ref.other.detach().clone()

    x = torch.randn(input_shape)
    r = ref(x)
    n = new(x)
    print("shape ref", r.shape, "new", n.shape)
    print("max diff", (r - n).abs().max().item())
    print("match", torch.equal(r, n))
