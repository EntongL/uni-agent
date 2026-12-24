import torch
import triton
import triton.language as tl


# Reference operator (reproduced exactly by the Triton kernel below):
#   x = torch.argmax(x, dim=1)     # reduce axis 1 (size C) -> shape [M, H, W], int64
#   x = torch.sinc(x)              # sinc(i) = sin(pi*i)/(pi*i), sinc(0) = 1, float32
#
# torch.argmax(x, dim=1) reduces the SECOND axis of the contiguous 4-D tensor
# x [M, C, H, W] (axis 1), producing [M, H, W].  Each output element (m, h, w) is
# the index j in [0, C) holding the max over the C values x[m, :, h, w]; on ties
# torch returns the first (smallest) index.
#
# Contiguous strides of x[m, c, h, w]:  (C*HW, HW, W, 1).  For fixed (m, h, w) the
# C values live at x_ptr + m*C*HW + h*W + w + c*HW.  The per-channel stride is HW
# (NOT W*C).  The previous attempt used c*W*C, reading the wrong memory.
#
# torch.sinc runs in float32 and does NOT fold sin(pi*i)==0.  The reachable argmax
# index domain is the integer range [0, C).  We evaluate sinc with a small
# integer-index table-free branch: sinc(i) = 1.0 for i==0 else sin(pi*i)/(pi*i)
# computed in float32 from a float32 pi, matching torch.sinc on reachable inputs.


@triton.jit
def _amax_sinc_kernel(x_ptr, out_ptr, M, C, H, W, HW, PI, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HW
    h = offs // W
    w = offs % W

    # x_ptr[m, c, h, w] contiguous stride for c is HW.
    base = x_ptr + pid_m * C * HW + h * W + w
    # C is small (channels).  Reduce over c by a fixed small unrolled max loop so we
    # support arbitrary C while keeping the kernel generic and tie-correct.
    mx = tl.full((BLOCK,), float("-inf"), dtype=tl.float32)
    idx = tl.zeros((BLOCK,), dtype=tl.int32)
    for c in range(C):
        v = tl.load(base + c * HW, mask=mask, other=float("-inf"))
        better = (v > mx)  # strictly greater -> keep FIRST index on ties
        idx = tl.where(better, c, idx)
        mx = tl.where(better, v, mx)

    idx_f = idx.to(tl.float32)
    pi_i = idx_f * PI
    sin_pi_i = tl.sin(pi_i)
    # sinc(0) == 1.0 exactly; else sin(pi*i)/(pi*i) in float32.
    sinc_val = tl.where(idx_f == 0.0, 1.0, sin_pi_i / pi_i)

    out = out_ptr + pid_m * HW + offs
    tl.store(out, sinc_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, C, H, W = x.shape
        out = torch.empty((M, H, W), dtype=torch.float32, device=x.device)
        HW = H * W
        BLOCK = 128
        grid = (M, triton.cdiv(HW, BLOCK))
        pi = float(torch.tensor(3.141592653589793, dtype=torch.float32).item())
        _amax_sinc_kernel[grid](x, out, M, C, H, W, HW, pi, BLOCK=BLOCK)
        return out
