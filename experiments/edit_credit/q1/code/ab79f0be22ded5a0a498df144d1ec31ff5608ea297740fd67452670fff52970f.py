import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_hardtanh_kernel(Pp, N,
                          BLOCK: tl.constexpr):
    # in-place fp32: P = hardtanh(relu(P)), one program per row
    pid = tl.program_id(0)
    rn = tl.arange(0, BLOCK)
    mask = rn < N
    p = tl.load(Pp + pid * N + rn, mask=mask, other=0.0)
    p = tl.maximum(p, 0.0)
    p = tl.minimum(p, 1.0)
    tl.store(Pp + pid * N + rn, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        B, K1 = x.shape
        H = self.fc1.out_features
        C = self.fc2.out_features

        # fc1: fp32 GEMM, bit-identical accumulation order to nn.Linear.
        h = torch.addmm(self.fc1.bias, x, self.fc1.weight.t())

        # relu + hardtanh (Triton fp32, exact); softmax via nn (bit-identical).
        _relu_hardtanh_kernel[(B,)](h, H, BLOCK=triton.next_power_of_2(H))
        h = self.softmax(h)

        # fc2: fp32 GEMM, bit-identical to nn.Linear.
        out = torch.addmm(self.fc2.bias, h, self.fc2.weight.t())
        return out
