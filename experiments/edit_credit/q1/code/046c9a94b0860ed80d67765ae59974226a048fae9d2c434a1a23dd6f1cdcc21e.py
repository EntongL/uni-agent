import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu(x_ptr, W_ptr, b_ptr, out_ptr,
                        C, D, BLK: tl.constexpr):
    # x: int64 class indices [N].  W: [D, C] row-major (Linear weight).  b: [D].
    # out[b, d] = relu( W[d, x[b]] + b[d] ).
    # Scalar row-major column gather (offset idx*D + d) -> one-hot semantics,
    # no 2D tl.dot required (works for any C).
    pid = tl.program_id(0)
    b = pid // D
    d0 = (pid % D) * BLK
    dd = d0 + tl.arange(0, BLK)
    idx = tl.load(x_ptr + b).to(tl.int32)          # scalar class index
    wsel = tl.load(W_ptr + idx * D + d0)           # (BLK,) = W[d0: , idx]
    bias = tl.load(b_ptr + d0)                     # (BLK,)
    acc = tl.maximum(wsel + bias, 0.0)
    tl.store(out_ptr + b * D + dd, acc)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        C = self.classes
        D = self.embedding_dim
        BLK = 64
        x = x.reshape(-1)
        N = x.numel()
        dev = x.device
        x64 = x.to(torch.int64)
        W = self.seq[0].weight          # [D, C]
        b = self.seq[0].bias            # [D]
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        nblk = (D + BLK - 1) // BLK
        grid = (N * nblk,)
        _onehot_linear_relu[grid](x64, W, b, out, C, D, BLK=BLK)
        return out
