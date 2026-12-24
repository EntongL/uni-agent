import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_fcn_relu_softmax_hardtanh_fcn_kernel(
    X, W1, B1, W2, B2, Y, P,
    K, H: tl.constexpr, C: tl.constexpr,
    BK1: tl.constexpr, BK2: tl.constexpr,
):
    # One fused pass over one batch row (program_id(0) = row m).
    #   z1[m,h] = relu( x[m,:] @ W1[h,:] + B1[h] )   (fp32 accumulator via tl.dot)
    #   p[m,h]  = hardtanh( softmax(z1[m,:]), 0, 1 )   (row round-tripped through P)
    #   y[m,c]  = p[m,:] @ W2[c,:] + B2[c]
    m = tl.program_id(0)

    # ---- fc1 + relu: z1[m, h] (1 x H dot, fp32 accumulate) ----
    offs_h = tl.arange(0, H)
    z1 = tl.zeros((H,), dtype=tl.float32)
    for k0 in range(0, K, BK1):
        offs_k = k0 + tl.arange(0, BK1)
        xm = tl.load(X + m * K + offs_k)                          # (BK1,)
        w1 = tl.load(W1 + offs_h[:, None] * K + offs_k[None, :])  # (H, BK1)
        z1 += tl.sum(tl.dot(xm[None, :], w1, out_dtype=tl.float32), axis=0)  # (H,)
    b1 = tl.load(B1 + offs_h)
    z1 = tl.maximum(z1 + b1, 0.0)                                 # relu

    # ---- softmax + hardtanh: p[m, h] (row round-trip through P) ----
    tl.store(P + m * H + offs_h, z1)
    x = tl.load(P + m * H + offs_h).to(tl.float32)
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    p = e / tl.sum(e, axis=0)
    p = tl.minimum(tl.maximum(p, 0.0), 1.0)                       # hardtanh(0,1)
    tl.store(P + m * H + offs_h, p.to(tl.float16))

    # ---- fc2: y[m, c] ----
    offs_c = tl.arange(0, C)
    y = tl.zeros((C,), dtype=tl.float32)
    for k0 in range(0, H, BK2):
        offs_h2 = k0 + tl.arange(0, BK2)
        pcol = tl.load(P + m * H + offs_h2)                       # (BK2,)
        w2 = tl.load(W2 + offs_c[:, None] * H + offs_h2[None, :])  # (C, BK2)
        y += tl.sum(w2 * pcol[None, :], axis=1)                    # (C,)
    b2 = tl.load(B2 + offs_c)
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
        p = torch.empty((M, H), dtype=x.dtype, device=dev)
        _fused_fcn_relu_softmax_hardtanh_fcn_kernel[(M,)](
            x, w1, b1, w2, b2, y, p, K, H, C, BK1=32, BK2=32
        )
        return y
