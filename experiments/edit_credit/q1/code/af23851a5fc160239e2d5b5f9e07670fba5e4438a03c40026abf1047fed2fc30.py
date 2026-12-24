import torch
import torch.npu  # noqa: F401  # remote NPU target: import-only, like the fp64 attempt that ran remote
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_f32(xp, yp, SB: tl.constexpr, B: tl.constexpr):
    r = tl.arange(0, SB)
    for b in range(0, B):
        x = tl.load(xp + b * SB + r)
        c = tl.cos(x.to(tl.float32))
        y = tl.cumsum(c, 0)
        tl.store(yp + b * SB + r, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.reshape(-1)
        x32 = xf.to(torch.float32)
        if not x32.is_contiguous():
            x32 = x32.contiguous()
        M = int(x32.numel())
        yf = torch.empty_like(x32)
        if M > 0:
            SB = min(triton.next_power_of_2(M), 4096)
            B = (M + SB - 1) // SB
            _cos_cumsum_f32[(1,)](x32, yf, SB=SB, B=B)
        return yf.to(x.dtype).reshape(x.shape)


if __name__ == "__main__":
    print("ok")
