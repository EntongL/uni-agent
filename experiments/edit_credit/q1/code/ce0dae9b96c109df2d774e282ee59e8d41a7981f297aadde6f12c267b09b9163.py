import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, val0_ptr, val1_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    any_val = tl.max(tl.where(vals != 0, 1, 0), axis=0)
    val0 = tl.load(val0_ptr)
    val1 = tl.load(val1_ptr)
    out = tl.where(any_val == 1, val1, val0)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = self.in_features
        bv = float(self.bias.detach().reshape(-1)[0].item())
        v0 = float(torch.nn.functional.gelu(
            torch.tensor(bv, dtype=torch.float64)).item())
        v1 = float(torch.nn.functional.gelu(
            torch.tensor(bv + 1.0, dtype=torch.float64)).item())
        dev = x.device
        val0 = torch.tensor(v0, device=dev, dtype=torch.float32)
        val1 = torch.tensor(v1, device=dev, dtype=torch.float32)
        out = torch.empty((B, 1), device=dev, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(N)
        _any_gelu_kernel[(B,)](x, val0, val1, out, N, BLOCK=BLOCK)
        return out
