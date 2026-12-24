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
            self.embedding_dim,
        )
        return out


@triton.jit
def _onehot_relu_linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr, embedding_dim: tl.constexpr):
    # out[p] = ReLU(one_hot(x[p]) @ W + bias), W: (num_classes, embedding_dim).
    # one_hot(x[p]) @ W selects row W[x[p]] of W, so the matvec reduces to a
    # single-row load plus the bias.  The column range is split into
    # power-of-two chunks sized by a constexpr loop bound (canonical Triton
    # idiom) so the arange argument stays a proper tl.constexpr.
    pid = tl.program_id(0)
    val = tl.load(x_ptr + pid)

    BLK: tl.constexpr = 128
    NUM_BLKS: tl.constexpr = (embedding_dim + BLK - 1) // BLK
    for i in tl.static_range(NUM_BLKS):
        n = i * BLK + tl.arange(0, BLK)
        m = n < embedding_dim
        w = tl.load(w_ptr + val * embedding_dim + n, mask=m, other=0.0)
        b = tl.load(b_ptr + n, mask=m, other=0.0)
        acc = tl.maximum(w + b, 0.0)
        tl.store(out_ptr + pid * embedding_dim + n, acc, mask=m)
