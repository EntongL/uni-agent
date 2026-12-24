import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self.classes = classes
        self.embedding_dim = embedding_dim

    def forward(self, x):
        batch_size = x.shape[0]
        device = x.device
        out = torch.empty((batch_size, self.embedding_dim), device=device, dtype=torch.float32)
        _onehot_relu_linear_kernel[(batch_size,)](
            x,
            self.seq[0].weight,
            self.seq[0].bias,
            out,
            self.classes,
            self.embedding_dim,
        )
        return out


@triton.jit
def _onehot_relu_linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr, num_classes, embedding_dim):
    # out[p] = ReLU(one_hot(x[p]) @ W + bias), W: (num_classes, embedding_dim).
    # one-hot row xv[i] = 1.0 iff i == x[p]; matvec accumulated over class axis.
    pid = tl.program_id(0)
    val = tl.load(x_ptr + pid)
    k = tl.arange(0, 16)
    xv = (k == val).to(tl.float32)

    BN = 512
    n = tl.arange(0, BN)
    nmask = n < embedding_dim

    acc = tl.zeros((BN,), dtype=tl.float32)
    for i in tl.static_range(16):
        w = tl.load(w_ptr + i * embedding_dim + n, mask=nmask, other=0.0)
        xi = tl.where(k == i, xv, 0.0)
        acc += tl.sum(xi * w)

    b = tl.load(b_ptr + n, mask=nmask, other=0.0)
    acc += b
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + pid * embedding_dim + n, acc, mask=nmask)
