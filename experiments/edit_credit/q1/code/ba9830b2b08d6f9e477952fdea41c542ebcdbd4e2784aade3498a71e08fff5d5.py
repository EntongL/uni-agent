import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(X, W, B, Y,
                               BSIZE, CLASSES, EMB,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // EMB
    d0 = (pid % EMB) * BLOCK_SIZE
    d_off = d0 + tl.arange(0, BLOCK_SIZE)
    d_mask = d_off < EMB

    # one-hot: y[b,d] = ReLU( W[x[b], d] + bias[d] )
    # load the one-hot index for this batch row (scalar)
    idx = tl.load(X + b)
    # gather weight row idx, columns d
    w_ptrs = W + idx * EMB + d_off
    w = tl.load(w_ptrs, mask=d_mask, other=0.0)
    bias = tl.load(B + d_off, mask=d_mask, other=0.0)
    acc = w + bias
    acc = tl.maximum(acc, 0.0)
    out_ptrs = Y + b * EMB + d_off
    tl.store(out_ptrs, acc, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.emb = int(embedding_dim)
        self.block = 256
        self.w = torch.empty(self.classes, self.emb, dtype=torch.float32)
        self.bias = torch.empty(self.emb, dtype=torch.float32)
        with torch.no_grad():
            torch.nn.init.kaiming_uniform_(self.w, a=5 ** 0.5)
            bound = 1.0 / (self.classes ** 0.5)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        dev = x.device
        x = x.contiguous().to(dev)
        w = self.w.to(dev)
        b = self.bias.to(dev)
        B = x.shape[0]
        out = torch.empty(B, self.emb, dtype=torch.float32, device=dev)
        BLOCK_SIZE = self.block
        grid = (B * self.emb // BLOCK_SIZE,)
        _onehot_linear_relu_kernel[grid](x, w, b, out, B, self.classes, self.emb,
                                         BLOCK_SIZE=BLOCK_SIZE)
        return out
