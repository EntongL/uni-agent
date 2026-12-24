import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_softmax_hardtanh_kernel(Pp, M,
                                  BLOCK: tl.constexpr):
    # One program per row (row length M). Computes, in place:
    #   P = hardtanh(relu(softmax(P, dim=1)))
    # relu is applied first (matches the reference module order) and then the
    # row is softmaxed over the surviving (non-zeroed) entries.
    pid = tl.program_id(0)
    rn = tl.arange(0, BLOCK)
    mask = rn < M

    p = tl.load(Pp + pid * M + rn, mask=mask, other=0.0)
    p = tl.maximum(p, 0.0)                      # relu

    m = tl.max(p, axis=0)
    e = tl.exp(p - m)                           # softmax (dim=1)
    s = tl.sum(e, axis=0)
    p = e / s

    p = tl.minimum(p, 1.0)                      # hardtanh upper (relu keeps >= 0)
    tl.store(Pp + pid * M + rn, p, mask=mask)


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

        # fc1: fp32 GEMM, bit-identical accumulation order to the reference.
        h = torch.addmm(self.fc1.bias, x, self.fc1.weight.t())

        # relu + softmax(dim=1) + hardtanh on the hidden row (Triton).
        _relu_softmax_hardtanh_kernel[(B,)](h, H, BLOCK=triton.next_power_of_2(H))

        # fc2: fp32 GEMM, bit-identical accumulation order to the reference.
        out = torch.addmm(self.fc2.bias, h, self.fc2.weight.t())
        return out
