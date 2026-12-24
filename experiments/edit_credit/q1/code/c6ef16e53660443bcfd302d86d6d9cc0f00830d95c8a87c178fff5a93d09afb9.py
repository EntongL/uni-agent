import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr,
                        B, C, H, W,
                        BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    # pid enumerates B*H*W positions
    # b = pid // (H*W), rem = pid % (H*W); h = rem // W; w = rem % W
    HW = H * W
    b = pid // HW
    rem = pid % HW
    h = rem // W
    w = rem % W

    # base offset for element [b, 0, h, w]
    base = b * (C * HW) + h * W + w
    c_off = tl.arange(0, BLOCK_C)
    mask = c_off < C
    # element [b, c, h, w] offset = b*(C*HW) + c*(H*W) + h*W + w
    offs = base + c_off * HW
    vals = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))

    # argmax over channels (first max index, matching torch.argmax)
    max_val = tl.max(vals, axis=0)
    # indices where equal to max
    eq = (vals == max_val) & mask
    idx = tl.where(eq, c_off, C)
    arg = tl.min(idx, axis=0)  # first max index

    # sinc(arg) = sin(pi*arg)/(pi*arg), sinc(0)=1
    arg_f = arg.to(tl.float32)
    pi = 3.14159265358979323846
    t = pi * arg_f
    s = tl.sin(t) / t
    s = tl.where(arg_f == 0.0, 1.0, s)

    out_off = b * HW + h * W + w
    tl.store(out_ptr + out_off, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        N = B * H * W
        BLOCK_C = triton.next_power_of_2(C)
        _argmax_sinc_kernel[(N,)](x, out, B, C, H, W, BLOCK_C=BLOCK_C)
        return out
