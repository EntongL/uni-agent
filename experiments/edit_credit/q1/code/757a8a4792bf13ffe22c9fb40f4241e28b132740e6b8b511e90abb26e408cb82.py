import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x, weight, bias, out,
                                 classes, embedding_dim,
                                 BLOCK_E: tl.constexpr):
    # x: (batch,) int64 indices
    # weight: (embedding_dim, classes) - nn.Linear weight
    # bias: (embedding_dim,)
    # out: (batch, embedding_dim)
    batch_idx = tl.program_id(0)
    if batch_idx < x.shape[0]:
        cls_idx = tl.load(x + batch_idx)
        # Load the column of weight for this class: weight[:, cls_idx]
        # weight is (embedding_dim, classes), so weight[e, c] is at e * classes + c
        e_offsets = tl.arange(0, BLOCK_E)
        # Load weight column: for each e, weight[e * classes + cls_idx]
        w_vals = tl.load(weight + e_offsets * classes + cls_idx)
        b_vals = tl.load(bias + e_offsets)
        # y = w * one_hot + bias = w[cls_idx] + bias, then ReLU
        result = tl.maximum(w_vals + b_vals, 0.0)
        tl.store(out + batch_idx * embedding_dim + e_offsets, result)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        # Match reference: nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        x = x.to(torch.int64)
        out = torch.empty((x.shape[0], self.embedding_dim),
                          dtype=self.linear.weight.dtype,
                          device=self.linear.weight.device)
        BLOCK_E = triton.next_power_of_2(self.embedding_dim)
        _one_hot_linear_relu_kernel[(x.shape[0],)](
            x, self.linear.weight, self.linear.bias, out,
            self.classes, self.embedding_dim,
            BLOCK_E=BLOCK_E,
        )
        return out
