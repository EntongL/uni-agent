import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(X, W, B, Y, EMB, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // EMB
    d0 = (pid % EMB) * BLOCK_SIZE
    d_off = d0 + tl.arange(0, BLOCK_SIZE)
    d_mask = d_off < EMB

    # y[b, d] = ReLU( one_hot[b] @ W^T + bias[d] )
    #           = ReLU( W[x[b], d] + bias[d] )
    idx = tl.load(X + b)
    w_ptrs = W + idx * EMB + d_off
    w = tl.load(w_ptrs, mask=d_mask, other=0.0)
    bias = tl.load(B + d_off, mask=d_mask, other=0.0)
    acc = w + bias
    acc = tl.maximum(acc, 0.0)
    tl.store(Y + b * EMB + d_off, acc, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.emb = int(embedding_dim)
        self.block = 128

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        w = self.seq[0].weight.to(dev).contiguous()
        b = self.seq[0].bias.to(dev).contiguous()
        EMB = self.emb
        B = x.shape[0]
        out = torch.empty((B, EMB), dtype=torch.float32, device=dev)
        grid = (B * EMB // self.block,)
        _onehot_linear_relu_kernel[grid](x, w, b, out, EMB, BLOCK_SIZE=self.block)
        return out
