import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(
    x_ptr,          # index tensor (flat length = C*B); int64 class ids
    w_ptr,          # [C, E] fp32 nn.Linear weight (contiguous)
    b_ptr,          # [E] fp32 nn.Linear bias
    out_ptr,        # [C, B] fp32 output, row-major: out[p] = ReLU(W[c]+b)
    B, E,
    BLOCK_E: tl.constexpr,
):
    # each output row p corresponds to index position p (class c); output shape (C, B)
    p = tl.program_id(0)
    c = tl.load(x_ptr + p)
    e = tl.arange(0, BLOCK_E)
    mask = e < E
    row = tl.load(w_ptr + c * E + e, mask=mask, other=0.0)
    bias = tl.load(b_ptr + e, mask=mask, other=0.0)
    res = tl.maximum(row + bias, 0.0)
    tl.store(out_ptr + p * E + e, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self._C = classes
        self._E = embedding_dim

    def forward(self, x):
        C = self._C
        E = self._E
        xf = x.reshape(-1)
        N = xf.shape[0]
        B = N // C
        out = torch.empty((C, B), device=x.device, dtype=torch.float32)
        W = self.seq[0].weight.detach().float()
        b = self.seq[0].bias.detach().float()
        BLOCK_E = triton.next_power_of_2(E)
        _onehot_linear_relu_kernel[(N,)](xf, W, b, out, B, E, BLOCK_E=BLOCK_E)
        return out
