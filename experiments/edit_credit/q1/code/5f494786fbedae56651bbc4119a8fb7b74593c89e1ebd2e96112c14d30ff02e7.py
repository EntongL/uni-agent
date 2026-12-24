import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x1_ptr, w1_ptr, out1_ptr, x2_ptr, w2_ptr, out2_ptr,
                  N1: tl.constexpr, N2: tl.constexpr, BLOCK1: tl.constexpr, BLOCK2: tl.constexpr):
    op = tl.program_id(1)
    row = tl.program_id(0)
    if op == 0:
        cols = tl.arange(0, BLOCK1)
        mask = cols < N1
        a = tl.load(x1_ptr + cols, mask=mask, other=0.0)
        b = tl.load(w1_ptr + row * N1 + cols, mask=mask, other=0.0)
        result = (a != 0) | (b != 0)
        tl.store(out1_ptr + row * N1 + cols, result.to(a.dtype), mask=mask)
    else:
        cols = tl.arange(0, BLOCK2)
        mask = cols < N2
        a = tl.load(x2_ptr + cols, mask=mask, other=0.0)
        b = tl.load(w2_ptr + row * N2 + cols, mask=mask, other=0.0)
        tl.store(out2_ptr + row * N2 + cols, a - b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.in_features_1 = in_features_1
        self.in_features_2 = in_features_2
        self.out_features = out_features
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        out1 = torch.empty(self.out_features, self.in_features_1, device=x1.device, dtype=x1.dtype)
        out2 = torch.empty(self.out_features, self.in_features_2, device=x2.device, dtype=x2.dtype)
        _fused_kernel[(self.out_features, 2)](
            x1, self.weight_1, out1,
            x2, self.weight_2, out2,
            self.in_features_1, self.in_features_2,
            BLOCK1=triton.next_power_of_2(self.in_features_1),
            BLOCK2=triton.next_power_of_2(self.in_features_2),
        )
        return out1, out2
