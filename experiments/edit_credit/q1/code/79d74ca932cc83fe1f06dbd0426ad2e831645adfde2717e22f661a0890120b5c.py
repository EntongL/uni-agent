import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_kernel(X, OUT, divisor, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid // (H * W)
    r = pid % (H * W)
    h = r // W
    w = r % W
    offs = tl.arange(0, BLOCK)
    base = ((c * H + h) * W + w)
    mask = offs < BLOCK
    x = tl.load(X + base + offs, mask=mask)
    tl.store(OUT + base + offs, x / divisor, mask=mask)


@triton.jit
def _expand_kernel(P, OUT, B, C1, H, W, C, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H * W)
    r = pid % (H * W)
    h = r // W
    w = r % W
    offs = tl.arange(0, BLOCK)
    mask = offs < BLOCK
    # P is (C1, 1, 1); element [c,0,0]
    p = tl.load(P + offs, mask=mask)
    base = ((b * C1 + offs) * H + h) * W + w
    tl.store(OUT + base, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C0, H, W = x.shape
        C = self.channels
        C1 = C - C0
        C2 = C - C0 - C1
        total = C0 + C1 + C2

        out = torch.empty((B, total, H, W), device=x.device, dtype=x.dtype)
        divisor = float(self.divisor)

        # Block size that divides W (W is a power of two in practice).
        Wp = triton.next_power_of_2(W)
        BLOCK = Wp if Wp <= 1024 else 1024

        # 1) x / divisor  -> channels [0, C0)
        _div_kernel[(B * C0 * H * W,)](
            x, out[:, :C0, :, :], divisor, C0, H, W, BLOCK=BLOCK,
        )

        # 2) tensor1.expand(B, C1, H, W) -> channels [C0, C0+C1)
        if C1 > 0:
            t1 = self.tensor1.reshape(-1)[:C1].to(x.dtype)
            _expand_kernel[(B * H * W,)](
                t1, out[:, C0:C0 + C1, :, :], B, C1, H, W, C1, BLOCK=BLOCK,
            )

        # 3) tensor2.expand(B, C2, H, W) -> channels [C0+C1, C0+C1+C2)
        if C2 > 0:
            t2 = self.tensor2.reshape(-1)[:C2].to(x.dtype)
            _expand_kernel[(B * H * W,)](
                t2, out[:, C0 + C1:C0 + C1 + C2, :, :], B, C2, H, W, C2, BLOCK=BLOCK,
            )

        return out
