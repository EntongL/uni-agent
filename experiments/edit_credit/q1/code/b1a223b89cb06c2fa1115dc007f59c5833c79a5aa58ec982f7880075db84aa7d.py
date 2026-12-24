import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(
    x_ptr,          # [B] int64 class indices
    w_ptr,          # [C, E] fp32 nn.Linear weight (contiguous)
    b_ptr,          # [E] fp32 nn.Linear bias
    out_ptr,        # [B, E] fp32 output
    C, E,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(x_ptr + pid)
    e = tl.arange(0, BLOCK_E)
    mask = e < E
    row = tl.load(w_ptr + idx * E + e, mask=mask, other=0.0)
    bias = tl.load(b_ptr + e, mask=mask, other=0.0)
    res = tl.maximum(row + bias, 0.0)
    tl.store(out_ptr + pid * E + e, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self._C = classes
        self._E = embedding_dim

    def forward(self, x):
        B = x.shape[0]
        C = self._C
        E = self._E
        out = torch.empty((B, E), device=x.device, dtype=torch.float32)
        W = self.seq[0].weight.detach().float()
        b = self.seq[0].bias.detach().float()
        BLOCK_E = triton.next_power_of_2(E)
        _onehot_linear_relu_kernel[(B,)](
            x, W, b, out, C, E, BLOCK_E=BLOCK_E
        )
        return out
