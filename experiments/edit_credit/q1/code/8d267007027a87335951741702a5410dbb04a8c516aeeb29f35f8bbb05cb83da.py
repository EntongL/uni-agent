import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Out,
                        HW,
                        BLOCK_SIZE: tl.constexpr,
                        NUM_C: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    base = pid * HW + offs
    max_v = tl.full((), float('-inf'), tl.float32)
    max_i = tl.zeros((), tl.int32)
    for c in tl.static_range(NUM_C):
        x = tl.load(X + base + c * HW, mask=mask, other=float('-inf'))
        is_new_max = (x > max_v) & mask
        max_v = tl.where(is_new_max, x, max_v)
        max_i = tl.where(is_new_max, c, max_i)

    m = tl.cast(max_i, tl.float32)
    pi_m = tl.constexpr(3.141592653589793) * m
    denom = pi_m
    sinc = tl.where(denom == 0.0, 1.0, tl.sin(denom) / denom)
    tl.store(Out + base, sinc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _argmax_sinc_kernel[(B,)](x, out, HW,
                                  BLOCK_SIZE=BLOCK_SIZE, NUM_C=C)
        return out


if __name__ == "__main__":
    m = ModelNew()
    x = torch.randn(16, 3, 256, 256)
    print(m(x).shape)
