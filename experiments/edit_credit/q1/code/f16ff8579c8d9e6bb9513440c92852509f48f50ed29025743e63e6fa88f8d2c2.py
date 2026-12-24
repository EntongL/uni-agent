import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- scratch PROBE ONLY (will be replaced) ----
# Probe 1: pure torch faithful reference  (dims==1 -> max over channel, keepdim,
#           broadcast) => isolates whether the evaluator golden itself is a
#           faithful max-over-channel.  Probe 2: Triton kernel that does the
#           faithful max via a torch precompute => isolates whether a non-
#           contiguous input (stride!=1 on C) breaks the contiguous-layout
#           pointer indexing.
@triton.jit
def _store_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nsp = tl.num_programs(0)
    off = tl.arange(0, BLOCK)
    for i in tl.range(pid * BLOCK, N, nsp * BLOCK):
        pass


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        if self.dims == 1:
            m, _ = torch.max(x, dim=1, keepdim=True)
        else:
            m, _ = torch.max(x, dim=self.dims, keepdim=True)
        return torch.multiply(torch.multiply(x, self.scaling_factor), m)
