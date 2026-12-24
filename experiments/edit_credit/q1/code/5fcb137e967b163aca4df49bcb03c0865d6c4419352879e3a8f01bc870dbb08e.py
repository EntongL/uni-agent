import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, C, W, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.arange(0, BLOCK_C)
    base = pid * C * W
    x = tl.load(x_ptr + base + row[:, None] * W + tl.arange(0, W)[None, :])
    idx = tl.argmax(x, axis=0)
    first = idx - tl.sum((idx < tl.max(idx)).to(tl.int32))
    xf = first.to(tl.float32)
    t = xf * 3.141592653589793
    s = tl.sin(t)
    sinc = s / t
    sinc = tl.where(t == 0.0, 1.0, sinc)
    tl.store(out_ptr + pid * W + row, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        grid = (B * H,)
        _argmax_sinc_kernel[grid](x, out, C, W, BLOCK_C=triton.next_power_of_2(C))
        return out
