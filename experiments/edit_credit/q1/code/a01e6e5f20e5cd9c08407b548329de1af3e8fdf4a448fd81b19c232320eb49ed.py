import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _triple_ln_kernel(L0, L1, L2, O0, O1, O2, eps, N0, N1, N2, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    l = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    mask = cols < N2
    if l == 0:
        x = tl.load(L0 + row * N0 + cols, mask=mask, other=0.0).to(tl.float32)
        N = N0
    elif l == 1:
        x = tl.load(L1 + row * N1 + cols, mask=mask, other=0.0).to(tl.float32)
        N = N1
    else:
        x = tl.load(L2 + row * N2 + cols, mask=mask, other=0.0).to(tl.float32)
        N = N2
    mean = tl.sum(x) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    if l == 0:
        tl.store(O0 + row * N0 + cols, y.to(O0.dtype.element_ty), mask=mask)
    elif l == 1:
        tl.store(O1 + row * N1 + cols, y.to(O1.dtype.element_ty), mask=mask)
    else:
        tl.store(O2 + row * N2 + cols, y.to(O2.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )
        self.eps = 1e-5

    def forward(self, x):
        l0, l1, l2 = self.layers["layer0"], self.layers["layer1"], self.layers["layer2"]
        y0 = F.linear(x, l0.weight, l0.bias)
        y1 = F.linear(y0, l1.weight, l1.bias)
        y2 = F.linear(y1, l2.weight, l2.bias)
        M = x.shape[0]
        N0, N1, N2 = y0.shape[1], y1.shape[1], y2.shape[1]
        o0 = torch.empty_like(y0)
        o1 = torch.empty_like(y1)
        o2 = torch.empty_like(y2)
        BLOCK = triton.next_power_of_2(N2)
        _triple_ln_kernel[(M, 3)](y0, y1, y2, o0, o1, o2, self.eps, N0, N1, N2, BLOCK=BLOCK)
        return o2
