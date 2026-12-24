import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, B, C, H, W, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    num_p = tl.num_programs(0)
    # total (b,h,w) elements; loop tiles with tl.num_programs(0) (fixed grid)
    total = B * H * W
    for start in range(pid, total, num_p):
        w = start % W
        hw = start // W
        h = hw % H
        b = hw // H

        # loop the channel (dim-1) axis with a 1-D tile
        c = tl.arange(0, BLOCK_C)
        cmask = c < C
        # x[b, c, h, w]: contiguous last dim is W, so per-channel step is H*W
        base = x_ptr + ((b * C + h) * W + w)
        x = tl.load(base + c * (H * W), mask=cmask, other=float("-inf"))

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
        _argmax_sinc_kernel[(256,)](
            x, out, B, C, H, W,
            BLOCK_C=triton.next_power_of_2(C),
        )
        return out
