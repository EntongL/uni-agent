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
        cols_a = tl.arange(0, BLOCK1)
        mask_a = cols_a < N1
        va = tl.load(x1_ptr + cols_a, mask=mask_a, other=0.0)
        wb = tl.load(w1_ptr + row * N1 + cols_a, mask=mask_a, other=0.0)
        result_a = (va != 0) | (wb != 0)
        tl.store(out1_ptr + row * N1 + cols_a, result_a.to(va.dtype), mask=mask_a)
    else:
        cols_b = tl.arange(0, BLOCK2)
        mask_b = cols_b < N2
        vb = tl.load(x2_ptr + cols_b, mask=mask_b, other=0.0)
        wc = tl.load(w2_ptr + row * N2 + cols_b, mask=mask_b, other=0.0)
        tl.store(out2_ptr + row * N2 + cols_b, vb - wc, mask=mask_b)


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
