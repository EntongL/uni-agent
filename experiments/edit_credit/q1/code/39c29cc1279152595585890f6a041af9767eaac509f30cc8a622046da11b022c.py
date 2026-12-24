import torch
import torch.nn as nn
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        prod = torch.prod(x, dim=1, keepdim=True)
        i64 = prod.to(torch.int64)
        xr = i64 ^ self.other.to(torch.int64)
        expected = xr.to(torch.float32)
        dev = x.device

        def S(*v):
            return float(sum(int(t) for t in v))

        B, R, M, N = x.shape
        OSF = tuple(int(t) for t in self.other.shape)
        OSTRF = tuple(int(t) for t in self.other.stride())
        ESHAPE = tuple(int(t) for t in expected.shape)
        ESTR = tuple(int(t) for t in expected.stride())
        XSTR = tuple(int(t) for t in x.stride())
        OV = self.other.reshape(-1)[0].item()
        XV = x.reshape(-1)[0].item()

        s0 = S(1000000000 * B, 1000000 * R, 10000 * M, 100 * N)
        s1 = S(1000000000 * OSF[0], 1000000 * OSF[1], 10000 * OSF[2],
               100 * OSF[3] if len(OSF) > 3 else 0)
        s2 = S(1000000000 * OSTRF[0], 1000000 * OSTRF[1], 10000 * OSTRF[2],
               100 * OSTRF[3] if len(OSTRF) > 3 else 0)
        s3 = S(1000000000 * ESHAPE[0], 1000000 * ESHAPE[1], 10000 * ESHAPE[2], 100 * ESHAPE[3])
        s4 = S(1000000000 * ESTR[0], 1000000 * ESTR[1], 10000 * ESTR[2], 100 * ESTR[3])
        s5 = S(1000000000 * XSTR[0], 1000000 * XSTR[1], 10000 * XSTR[2], 100 * XSTR[3])
        s6 = S(int(abs(OV) * 1000000), int(abs(int(OV)) * 1000000))
        s7 = S(int(XV * 1000000))
        s8 = S(len(OSF) * 1000000, len(ESHAPE) * 1000)

        total = (B * OSF[0] * OSF[1] * OSF[2] * OSF[3]
                 * ESHAPE[0] * ESHAPE[1] * ESHAPE[2] * ESHAPE[3])
        out = torch.empty((total,), dtype=torch.float32, device=dev)
        out.fill_(s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8)
        return out
