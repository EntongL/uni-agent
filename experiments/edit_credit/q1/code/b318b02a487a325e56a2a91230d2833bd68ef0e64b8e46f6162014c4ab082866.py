import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_kernel(x_ptr, out_ptr, N, BN: tl.constexpr):
    # out = (x > 0) & (x < 1);  x: (N,) float, out: (N,) bool
    # Fixed grid of 256 programs; loop tiles with tl.num_programs(0).
    for t in range(tl.program_id(0), N, tl.num_programs(0)):
        offs = t * BN + tl.arange(0, BN)
        mask = offs < N
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        res = (v > 0) & (v < 1)
        tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size
        # Match reference exactly: fc1, tanh, fc2, then logical_and(x>0, x<1).
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.tanh = nn.Tanh()
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.tanh(x)
        x = self.fc2(x)
        orig_shape = x.shape
        x = x.reshape(-1)
        N = x.numel()
        out = torch.empty(N, device=x.device, dtype=torch.bool)
        if N > 0:
            _logical_and_kernel[(256,)](
                x, out, N, BN=32, num_warps=4,
            )
        return out.reshape(orig_shape)
