import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU (num_parameters=1 -> scalar weight broadcast to all C channels) followed by
# F.normalize(x, p=2, dim=1): L2-normalize each (n, c, :) plane by the per-sample
# channel sum of squared PReLU activations.
#
# Each program owns one (n, c) plane of size HW = H*W.  The per-sample normalization
# sum is independent of c, so it is computed by looping over all C planes for a fixed n.
@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr, C, HW,
                            BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)

    # Whole-sample squared sum of PReLU over all C planes of this n (== dim=1 reduce).
    sumsq = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for c in tl.range(0, C):
        pc = x_ptr + pid_n * C * HW + c * HW + offs
        w = tl.load(w_ptr + c)
        x1 = tl.load(pc)
        prelu1 = tl.where(x1 >= 0.0, x1, w * x1)
        sumsq += tl.sum(prelu1 * prelu1)
    norm = tl.rsqrt(sumsq + 1e-12)

    # This program's own plane.
    pc = x_ptr + pid_n * C * HW + pid_c * HW + offs
    w = tl.load(w_ptr + pid_c)
    x2 = tl.load(pc)
    prelu2 = tl.where(x2 >= 0.0, x2, w * x2)
    tl.store(out_ptr + pid_n * C * HW + pid_c * HW + offs, prelu2 * norm)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W

        w = self.prelu.weight
        if w.dim() != 1 or w.numel() != C:
            w = torch.full((C,), w.reshape(-1)[0].item(), dtype=w.dtype, device=x.device)
        w = w.contiguous()

        out = torch.empty_like(x)
        _prelu_normalize_kernel[(N, C)](x, w, out, C, HW,
                                        BLOCK_SIZE=triton.next_power_of_2(HW))
        return out
