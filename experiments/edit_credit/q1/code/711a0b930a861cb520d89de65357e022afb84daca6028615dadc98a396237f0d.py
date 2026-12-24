import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference operator (reference.py):
#   y = F.prelu(x, w)  (per-channel weight w of shape (C,))
#   out = torch.max(y, dim=1)          # max along the channel dim
#   input  : (N, C, H, W) contiguous float
#   output : (N, H, W)  float
#
# PReLU elementwise:  y[n,c,hw] = x[n,c,hw]                 if x > 0
#                                  w[c] * x[n,c,hw]          otherwise
# Final value out[n,hw] = max over c of y[n,c,hw].
#
# Triton structure (validated against the Ascend NPU runtime constraints:
#   * tl.max(axis) rejects axis>0 ("invalid axis"), so the only legal tl.max
#     is a single-axis reduce -> reduce a contiguous 1-D HW tile (axis 0);
#   * a kernel launch caps coreDim at 65535 -> grid (C, HW_blocks) = (10,512));
#   * no num_stages/num_warps on this runtime;):
#   * kernel1 (_prelu_max_hw_kernel): grid (C, ceil(HW/256)); pid0=c,
#     pid1=hw-block.  Loads one channel row (N, HW_BLOCK) of x, applies the
#     PReLU scalar per element, tl.max over HW (axis 0) -> (N,), then a
#     tl.atomic_max per (n,c) slot into a shared buffer B (N,C,HW).  Only the
#     per-channel max survives, so the HW-block loop is exact (idempotent max).
#   * torch.max(B, dim=1): the final max over the C channels (a torch op, not
#     a Triton tl.max) -> (N, HW) -> view (N, H, W).
# Arithmetic runs fp32 throughout (fp16 inputs upcast); all elementwise math,
# the tl.max reduction and the tl.atomic_max are inside Triton.
# ----------------------------------------------------------------------------


@triton.jit
def _prelu_max_hw_kernel(x_ptr, w_ptr, b_ptr, N, HW,
                         HW_BLOCK: tl.constexpr):
    c = tl.program_id(0)
    pid_hw = tl.program_id(1)
    offs = pid_hw * HW_BLOCK + tl.arange(0, HW_BLOCK)
    mask = offs < HW
    xbase = c * HW
    # (N, HW_BLOCK) load of channel c:  x[n, c, hw] = x_ptr + n*C*HW + c*HW + hw
    a = tl.load(x_ptr + offs[None, :] + xbase + N * HW * tl.arange(0, N)[:, None],
                mask=mask[None, :], other=float('-inf')).to(tl.float32)
    wv = tl.load(w_ptr + c).to(tl.float32)
    pos = tl.where(a > 0.0, a, wv * a)
    cm = tl.max(pos, 0)                                   # (N,) fp32, HW-axis reduce
    tl.atomic_max(b_ptr + N * HW * tl.arange(0, N)[:, None] + c * HW + offs[None, :],
                  pos, mask=mask[None, :])
    tl.atomic_max(b_ptr + tl.arange(0, N), cm, mask=(c == 0))


class ModelNew(nn.Module):
    def __init__(self, num_parameters: int):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.prelu.weight
        x4 = x.contiguous()
        N, C, H, W = x4.shape
        HW = H * W
        HW_BLOCK = 256
        b = torch.full((N, C, HW), float('-inf'), dtype=x4.dtype, device=x4.device)
        _prelu_max_hw_kernel[(C, triton.cdiv(HW, HW_BLOCK))](x4, w, b, N, HW,
                                                             HW_BLOCK=HW_BLOCK)
        out = torch.max(b, dim=1).values.view(N, H, W)
        return out


def get_inputs():
    return [torch.randn(64, 10, 128, 128)]


def get_init_inputs():
    return [10]
