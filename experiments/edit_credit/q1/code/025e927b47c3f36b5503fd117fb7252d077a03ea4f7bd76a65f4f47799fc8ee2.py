import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(
    idx_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    N,          # number of rows (batch)
    C,          # number of classes
    ED,         # embedding_dim
    BLOCK_ED: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)

    offs_ed = tl.arange(0, BLOCK_ED)
    mask_ed = offs_ed < ED

    # W has shape (ED, C); output channel ed for row i is W[ed, idx] + b[ed]
    w = tl.load(w_ptr + offs_ed * C + idx, mask=mask_ed)
    b = tl.load(b_ptr + offs_ed, mask=mask_ed)
    y = w + b
    y = tl.maximum(y, 0.0)

    out = out_ptr + pid * ED + offs_ed
    tl.store(out, y, mask=mask_ed)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        # Same initialization as the reference's nn.Linear(classes, embedding_dim)
        self.weight = nn.Parameter(torch.empty((embedding_dim, classes)))
        self.bias = nn.Parameter(torch.empty((embedding_dim,)))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        fan_in = classes
        bound = 1.0 / (fan_in ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.reshape(-1)
        N = x.numel()
        ED = self.embedding_dim
        C = self.classes

        idx = x.to(torch.int32).contiguous()
        w = self.weight.contiguous()
        b = self.bias.contiguous()

        out = torch.empty((N, ED), dtype=torch.float32, device=x.device)

        BLOCK_ED = triton.next_power_of_2(ED)
        _one_hot_linear_relu_kernel[(N,)](
            idx, w, b, out,
            N, C, ED,
            BLOCK_ED=BLOCK_ED,
        )
        return out
