import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(X, Out, power_factor, erf_scale, N, BLOCK_SIZE: tl.constexpr):
    # Fixed 256-program grid; each program strides through its own lanes.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = pid * BLOCK_SIZE
    for _ in range(0, (N - offs - 1) // BLOCK_SIZE + 1):
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        # x^power_factor  (power_factor == 2.0 here, but keep it general via
        # the sign-preserving exp/log identity).
        sgn = tl.where(x < 0.0, -1.0, 1.0)
        p = sgn * tl.exp(power_factor * tl.log(tl.abs(x) + 1e-38))
        # erf(p * erf_scale) using Triton's native erf, then round to the
        # reference output dtype (bfloat16).
        r = tl.erf(p * erf_scale)
        tl.store(Out + offs, r.to(Out.dtype.element_ty), mask=mask)
        # Advance the index every iteration so each output lane is written
        # exactly once (a fixed index here would overwrite the same slot).
        offs += BLOCK_SIZE * nprog


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        x = x.contiguous()
        # Reference: torch.pow(fp32)->fp32, torch.erf->bfloat16.  Match the
        # reference output dtype (bfloat16).
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 1024
        _pow_erf_kernel[(256,)](
            x, out, self.power_factor, self.erf_scale, N, BLOCK_SIZE
        )
        return out
