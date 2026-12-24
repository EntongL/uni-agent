import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, B, C, H, W, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    w = pid % W
    hw = pid // W
    h = hw % H
    b = hw // H

    c = tl.arange(0, BLOCK_C)
    mask = c < C
    # row[c,0] == c : x[b, c, h, w] (contiguous last dim is W, so W*H is the
    # (b,c,h) stride and W is the (b,c,h,w)->(b,c,h) offset within a (b,c) plane)
    base = x_ptr + ((b * C + h) * W + w)
    x = tl.load(base + c[:, 0] * W * H, mask=mask[:, 0], other=float("-inf"))

    # torch.argmax over the channel axis: index of the first maximal element
    j = tl.argmax(x, axis=0)
    xf = j.to(tl.float32)
    t = xf * 3.141592653589793
    s = tl.sin(t)
    sinc = tl.where(t == 0.0, 1.0, s / t)

    # out[b, h, w]
    tl.store(out_ptr + ((b * H + h) * W + w), sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        _argmax_sinc_kernel[(B * H * W,)](
            x, out, B, C, H, W,
            BLOCK_C=triton.next_power_of_2(C),
        )
        return out
