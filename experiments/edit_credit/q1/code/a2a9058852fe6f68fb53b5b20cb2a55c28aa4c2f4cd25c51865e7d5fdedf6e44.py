import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_fcn_relu_softmax_hardtanh_fcn_kernel(
    X, W1, B1, W2, B2, Y,
    K, H: tl.constexpr, C: tl.constexpr,
    BK1: tl.constexpr, BK2: tl.constexpr,
):
    # One fused pass over one batch row (program_id(0) = row m).
    # All products are accumulated in fp32 (operands cast to fp32) to match
    # nn.Linear's fp32 accumulation.
    #   z1[m,h] = relu( x[m,:] @ W1[h,:] + B1[h] )
    #   p[m,h]  = hardtanh( softmax(z1[m,:]), 0, 1 )
    #   y[m,c]  = p[m,:] @ W2[c,:] + B2[c]
    m = tl.program_id(0)

    # ---- fc1 + relu: z1[m, h] (H in registers) ----
    offs_h = tl.arange(0, H)
    z1 = tl.zeros((H,), dtype=tl.float32)
    for k0 in range(0, K, BK1):
        offs_k = k0 + tl.arange(0, BK1)
        xm = tl.load(X + m * K + offs_k).to(tl.float32)             # (BK1,)
        w1 = tl.load(W1 + offs_h[:, None] * K + offs_k[None, :]).to(tl.float32)  # (H, BK1)
        z1 += tl.sum(w1 * xm[None, :], axis=1)                      # (H,)
    b1 = tl.load(B1 + offs_h).to(tl.float32)
    z1 = tl.maximum(z1 + b1, 0.0)                                   # relu

    # ---- softmax + hardtanh: p[m, h] ----
    zmax = tl.max(z1, axis=0)
    e = tl.exp(z1 - zmax)
    p = e / tl.sum(e, axis=0)
    p = tl.minimum(tl.maximum(p, 0.0), 1.0)                         # hardtanh(0,1)

    # ---- fc2: y[m, c] ----
    offs_c = tl.arange(0, C)
    y = tl.zeros((C,), dtype=tl.float32)
    for k0 in range(0, H, BK2):
        offs_h2 = k0 + tl.arange(0, BK2)
        # p[m, h2] for this tile: (BK2,1) x (1,H) index gather -> (BK2,H) -> reduce -> (BK2,)
        pcol = tl.sum(tl.where(offs_h2[:, None] == offs_h[None, :], p[None, :], 0.0), axis=1)
        w2 = tl.load(W2 + offs_c[:, None] * H + offs_h2[None, :]).to(tl.float32)  # (C, BK2)
        y += tl.sum(w2 * pcol[None, :], axis=1)                      # (C,)
    b2 = tl.load(B2 + offs_c).to(tl.float32)
    y = y + b2

    tl.store(Y + m * C + offs_c, y.to(Y.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        # nn.Linear submodules own the weights; .npu() moves them to the input device.
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        w1 = self.fc1.weight.to(dev)
        b1 = self.fc1.bias.to(dev)
        w2 = self.fc2.weight.to(dev)
        b2 = self.fc2.bias.to(dev)
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes

        y = torch.empty((M, C), dtype=x.dtype, device=dev)
        _fused_fcn_relu_softmax_hardtanh_fcn_kernel[(M,)](
            x, w1, b1, w2, b2, y, K, H, C, BK1=32, BK2=32
        )
        return y
