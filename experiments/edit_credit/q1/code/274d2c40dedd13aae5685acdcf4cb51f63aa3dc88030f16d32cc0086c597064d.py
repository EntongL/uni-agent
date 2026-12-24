import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hardtanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # hardtanh(x) = clamp(x, min_val=0.0, max_val=1.0)
    y = tl.minimum(x, 1.0)
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features=None, out_features=None):
        super().__init__()
        if in_features is None:
            in_features = 1024
        if out_features is None:
            out_features = 512
        self.in_features = in_features
        self.out_features = out_features
        # self.linear (nn.Linear) owns the Linear weight/bias as real Parameters.
        # nn.Module.__getattr__ dispatches nn.Parameter / nn.Module instances to
        # __getattr__ (not vars()), so self.linear / self.weight / self.bias never
        # shadow the inherited nn.Module.to / npu / device / __call__ / train /
        # eval methods.  No Parameter/Module attribute is shadowed.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features

        # Real Triton operator: apply the reference's nn.Hardtanh(min=0,max=1)
        # elementwise.  The reference calls F.hardtanh(x) then self.hardtanh(x)
        # (identical clamps) -> clamp(x,0,1); the two clamps compose to one, so a
        # single elementwise clamp equals the reference's pre-Linear result.
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _hardtanh_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)

        # Linear step on the shared (state-dict) weight; forward signature and
        # return structure preserved.
        out = F.linear(y, self.linear.weight, self.linear.bias)
        return out
