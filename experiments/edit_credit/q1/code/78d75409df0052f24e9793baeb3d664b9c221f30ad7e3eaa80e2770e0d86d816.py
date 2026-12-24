import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, C, BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.arange(0, BLOCK_C)
    col = tl.arange(0, BLOCK_W)
    base = pid * C * BLOCK_W
    x = tl.load(x_ptr + base + row[:, None] * BLOCK_W + col[None, :])
    mx = tl.max(x, axis=0)
    eq = x == mx[None, :]
    # exact argmax with tie-break to smallest index:
    # argmax over (eq, then -index); only equal-max rows compete.
    score = tl.where(eq, -col[None, :].to(tl.float32), float("-inf"))
    j = tl.argmax(score, axis=0)
    xf = j.to(tl.float32)
    t = xf * 3.141592653589793
    s = tl.sin(t)
    sinc = s / t
    sinc = tl.where(t == 0.0, 1.0, sinc)
    tl.store(out_ptr + pid * BLOCK_W + row, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        grid = (B * H,)
        _argmax_sinc_kernel[grid](
            x, out, C,
            BLOCK_C=triton.next_power_of_2(C),
            BLOCK_W=triton.next_power_of_2(W),
        )
        return out
