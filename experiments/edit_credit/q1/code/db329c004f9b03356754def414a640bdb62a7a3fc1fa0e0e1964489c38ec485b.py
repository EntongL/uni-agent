import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference operator (from reference.py):
#   PReLU(x, per-channel weight)  then  max along dim=1 (channel)
#   input  : (N, C, H, W) contiguous float
#   weight : (C,)  (nn.PReLU(num_parameters=C))
#   output : (N, H, W)  float
#
# Fused into one Triton kernel: one program per output (n, hw) position,
# looping over the C channel tiles and reducing the per-channel PReLU value
# with tl.max (dim=1 -> max over channels, keeping the H*W axis).
# ----------------------------------------------------------------------------


@triton.jit
def _prelu_max_kernel(x_ptr, w_ptr, out_ptr,
                      C, HW,
                      HW_BLOCK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_offs = pid_hw * HW_BLOCK + tl.arange(0, HW_BLOCK)
    hw_mask = hw_offs < HW
    x_base = x_ptr + pid_n * (C * HW)
    out_base = out_ptr + pid_n * HW + hw_offs

    # tl.max over the C axis (dim=1 of the [C, HW] tile); returns [HW].
    acc = tl.full((HW_BLOCK,), float("-inf"), tl.float32)
    for c in tl.range(0, C):
        a = tl.load(x_base + c * HW + hw_offs, mask=hw_mask, other=float("-inf"))
        w = tl.load(w_ptr + c)
        a32 = a.to(tl.float32)
        w32 = w.to(tl.float32)
        pos = tl.where(a32 > 0.0, a32, w32 * a32)
        acc = tl.maximum(acc, tl.max(pos, 1))

    tl.store(out_base, acc, mask=hw_mask)


def _pick_hw_block(hw: int) -> int:
    for cand in (4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        if cand <= hw:
            return cand
    return 1


def _run_fused(x4: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    C = x4.shape[1]
    HW = x4.shape[2] * x4.shape[3]
    HW_BLOCK = _pick_hw_block(HW)
    grid = (x4.shape[0], triton.cdiv(HW, HW_BLOCK))
    _prelu_max_kernel[grid](x4, w, out, C, HW, HW_BLOCK=HW_BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_parameters: int):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.prelu.weight
        x4 = x.contiguous()
        out = torch.empty((x4.shape[0], x4.shape[2], x4.shape[3]),
                          dtype=x4.dtype, device=x4.device)
        return _run_fused(x4, w, out)


def get_inputs():
    return [torch.randn(64, 10, 128, 128)]


def get_init_inputs():
    return [10]
