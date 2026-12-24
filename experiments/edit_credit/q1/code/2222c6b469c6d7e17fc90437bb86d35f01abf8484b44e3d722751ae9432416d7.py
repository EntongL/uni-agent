import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu(x_ptr, Wx_ptr, out_ptr, C, D, BLK: tl.constexpr):
    # Wx[d, c] = W[d, c] for c < C ;  Wx[d, C] = bias[d].
    # out[b, d] = relu( sum_c onehot[b, c] * Wx[d, c] )
    #           = relu( W[d, x[b]] + bias[d] )   (one-hot selects exactly one class)
    pid = tl.program_id(0)
    b = pid // D
    d0 = (pid % D) * BLK
    dd = d0 + tl.arange(0, BLK)
    idx = tl.load(x_ptr + b).to(tl.int32)          # scalar class index
    wsel = tl.load(Wx_ptr + idx * D + d0)          # (BLK,) = W[d0: , idx]
    bias = tl.load(Wx_ptr + C * D + d0)            # (BLK,) = bias[d0: ]
    acc = wsel + bias
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + b * D + dd, acc)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        # Reference Linear/ReLU: weight/bias params are initialized & captured
        # by the harness exactly like the reference Model.
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        # Fold bias into an augmented matrix [D, C+1]; rebuilt from the Linear
        # params on each forward so it always matches the reference weights.
        self.Wx = nn.Parameter(torch.zeros(self.embedding_dim, self.classes + 1))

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
        Wx = self.Wx
        Wx[:, :C].copy_(W)
        Wx[:, C].copy_(b)
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        nblk = (D + BLK - 1) // BLK
        grid = (N * nblk,)
        _onehot_linear_relu[grid](x64, Wx, out, C, D, BLK=BLK)
        return out
