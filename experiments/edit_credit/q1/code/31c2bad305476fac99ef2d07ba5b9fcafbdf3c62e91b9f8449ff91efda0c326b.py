import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x, weight, bias, out,
                                 classes, embedding_dim,
                                 BLOCK_E: tl.constexpr):
    batch_idx = tl.program_id(0)
    idx = tl.load(x + batch_idx)
    e_off = tl.arange(0, BLOCK_E)
    mask = e_off < embedding_dim
    # weight is (embedding_dim, classes), we want column idx
    w_col = tl.load(weight + e_off * classes + idx, mask=mask, other=0.0)
    b = tl.load(bias + e_off, mask=mask, other=0.0)
    result = tl.maximum(w_col + b, 0.0)
    tl.store(out + batch_idx * embedding_dim + e_off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        x = x.to(self.linear.weight.device)
        out = torch.empty((x.shape[0], self.embedding_dim),
                          device=self.linear.weight.device, dtype=self.linear.weight.dtype)
        _one_hot_linear_relu_kernel[(x.shape[0],)](
            x, self.linear.weight, self.linear.bias, out,
            self.classes, self.embedding_dim,
            BLOCK_E=512,
        )
        return out
