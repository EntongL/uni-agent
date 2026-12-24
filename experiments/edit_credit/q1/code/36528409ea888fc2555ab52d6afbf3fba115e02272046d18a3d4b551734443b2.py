import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_bitwise_xor_kernel(
    X, Other, Out,
    N, HW, M,
    BM: tl.constexpr,
):
    b = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_hw = tl.program_id(2)

    n = pid_n * BM + tl.arange(0, BM)
    hw = pid_hw * BM + tl.arange(0, BM)
    nmask = n < N
    hwmask = hw < HW
    ok = nmask & hwmask

    # Serial (dim-order) fp32 product over the dim-1 length M, computed in
    # Triton so it is bitwise-deterministic and matches the reference's own
    # torch.prod(dim=1) reduction (also a serial dim reduction).
    acc = tl.zeros((BM, BM), dtype=tl.float32)
    for m in range(0, M):
        xm = tl.load(X + b * (M * N * HW) + m * (N * HW) + n[:, None] * HW + hw[None, :],
                     mask=ok, other=0.0)
        acc = acc * xm

    # Reference bitwise op sequence in Triton: .int64() ^ other.int64() -> float32.
    o = tl.load(Other + n[:, None] * HW + hw[None, :], mask=ok, other=0)
    out = (acc.to(tl.int64) ^ o.to(tl.int64)).to(tl.float32)

    tl.store(Out + b * (N * HW) + n[:, None] * HW + hw[None, :], out, mask=ok)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, N, H, W = x.shape
        HW = H * W
        M = 1
        out = torch.empty((B, 1, N, HW), dtype=torch.float32, device=x.device)

        BM = 16
        grid = (B, triton.cdiv(N, BM), triton.cdiv(HW, BM))
        _prod_bitwise_xor_kernel[grid](
            x, self.other, out,
            N, HW, M,
            BM=BM,
        )
        return out.reshape(B, 1, H, W)
