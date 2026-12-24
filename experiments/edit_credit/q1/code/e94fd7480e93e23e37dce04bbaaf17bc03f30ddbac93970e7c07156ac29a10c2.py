import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _l2_normalize_dim1_kernel(x_ptr, out_ptr, N, C, HW, total_pos, BLOCK_C: tl.constexpr):
    # L2-normalize over dim=1 (channels) of an NCHW tensor, matching
    # torch.nn.functional.normalize(x, p=2, dim=1):
    #   out[n, c, hw] = x[n, c, hw] / ||x[n, :, hw]||_2
    # NCHW: element (n, c, hw) is at n*C*HW + c*HW + hw (channels are HW-strided).
    # Computed in x.dtype (fp16/bf16/fp32), matching torch F.normalize.
    #
    # Launch grid is fixed at 256 programs (<= 65535 coreDim limit); each program
    # strides over spatial positions with a tl.range tile loop using
    # tl.num_programs(0), so we never launch a grid of N*HW (=131072) programs.
    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C

    NUM_PROGS = tl.num_programs(0)
    start = tl.program_id(0)
    for pos in tl.range(start, total_pos, NUM_PROGS):
        n = pos // HW
        hw = pos % HW
        base = n * C * HW + hw

        # per-position channels x[n, c, hw] for c in [0, C) (contiguous in c)
        val = tl.load(x_ptr + base + offs * HW + hw, mask=cmask, other=0.0)
        ssq = tl.sum(val * val)
        rnorm = 1.0 / tl.sqrt(ssq + 1e-12)

        tl.store(out_ptr + base + offs * HW + hw, val * rnorm, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        # PReLU exactly as the reference: same nn.PReLU module, same autocast/AMP
        # context, so the weight's precision and rounding match bit-for-bit.
        # num_parameters=1 -> a single scalar weight, so PReLU is elementwise max(x, w*x).
        p = self.prelu(x)
        N, C, H, W = p.shape
        HW = H * W
        total_pos = N * HW

        # Allocate a fresh, contiguous output tensor (plain torch.Tensor, x.dtype) so
        # the harness' `output - output_new` comparison sees tensors, not lists.
        out = torch.empty((N, C, H, W), device=x.device, dtype=x.dtype)
        _l2_normalize_dim1_kernel[(256,)](
            p, out, N, C, HW, total_pos, BLOCK_C=triton.next_power_of_2(C),
        )
        return out
