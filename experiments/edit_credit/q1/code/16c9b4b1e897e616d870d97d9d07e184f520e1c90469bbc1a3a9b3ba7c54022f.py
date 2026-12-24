import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(idx_ptr, w_ptr, b_ptr, out_ptr,
                               B, C, D,
                               BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    k = tl.load(idx_ptr + pid_b)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    # nn.Linear.weight has shape (D, C); F.linear(x,W)=x@W^T => out[b,d]=W[d,k]
    w = tl.load(w_ptr + offs_d * C + k)
    b = tl.load(b_ptr + offs_d)
    res = tl.maximum(w + b, 0.0)
    tl.store(out_ptr + pid_b * D + offs_d, res)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self._seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self.register_buffer("weight", self._seq[0].weight.detach().clone())
        self.register_buffer("bias", self._seq[0].bias.detach().clone())

    def forward(self, x):
        idx = x.reshape(-1).to(torch.int32)
        B = idx.numel()
        C = self.classes
        D = self.embedding_dim
        out = torch.empty((B, D), dtype=torch.float32, device=x.device)
        BLOCK_D = 128
        grid = (B, triton.cdiv(D, BLOCK_D))
        _onehot_linear_relu_kernel[grid](idx, self.weight, self.bias, out,
                                         B, C, D, BLOCK_D=BLOCK_D)
        return out
