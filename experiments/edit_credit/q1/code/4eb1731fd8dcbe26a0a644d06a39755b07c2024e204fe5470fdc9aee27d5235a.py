import torch
import torch.nn as nn
import triton
import triton.language as tl


# PROBE (attempt-2): learn remote Triton semantics + block shape before the
# real fused argsort.  Each program = one (batch, feature) row of length W.
# Loads the (B, W) block of that row, tl.sorts along axis 0, then
# out[f, w] = sum over b of the sorted element [f, w].
#   - if tl.sort reduced axis 0 (per column, per-feature): every row's sum is
#     identical  ->  out[b, f, :] == constant (same across f and b).
#   - if tl.sort reduced axis 1 (per row, across features): row f is sorted
#     ascending -> out[b, f, W-1] == that row's max.
# Deliberately wrong vs torch.argsort (correctness must fail) but reveals
# (a) which axis tl.sort reduces on this build and (b) that one (256, 256)
# block with NO extra 256x2 tensor launches on the NPU (coreDim ~ 256*256).
@triton.jit
def _probe_kernel(x_ptr, out_ptr, W: tl.constexpr, BLOCK_B: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, W)
    xb = tl.load(x_ptr + (r * W + offs[:, None]) * W + offs[None, :])  # (B, W)
    sb = tl.sort(xb, 0)                                                 # (B, W)
    tl.store(out_ptr + (r * W + offs[:, None]) * W + offs[None, :],
             tl.sum(sb, 1))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        W = x.shape[-1]
        R = x.numel() // W
        x2 = x.reshape(R, W)
        out = torch.empty((R, W), dtype=torch.float32, device=x.device)
        _probe_kernel[(R,)](x2, out, W, BLOCK_B=triton.next_power_of_2(x.numel() // W))
        return out.reshape(-1)
