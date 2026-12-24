import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    classes, embedding_dim,
    BLOCK_E: tl.constexpr,
):
    # x_ptr: (batch,) int64 indices
    # weight_ptr: (embedding_dim, classes) - nn.Linear weight is (out_features, in_features)
    # bias_ptr: (embedding_dim,)
    # out_ptr: (batch, embedding_dim)
    batch_idx = tl.program_id(0)
    # Load the class index for this batch element
    cls_idx = tl.load(x_ptr + batch_idx)
    # For each embedding dimension, compute: sum over classes of one_hot[cls] * weight[e, c]
    # one_hot[cls] is 1 only at position cls_idx, so result = weight[e, cls_idx] + bias[e]
    # Then apply ReLU
    e_offsets = tl.arange(0, BLOCK_E)
    e_mask = e_offsets < embedding_dim
    # Load weight column for cls_idx: weight[e, cls_idx] for all e
    w_vals = tl.load(weight_ptr + e_offsets * classes + cls_idx, mask=e_mask, other=0.0)
    b_vals = tl.load(bias_ptr + e_offsets, mask=e_mask, other=0.0)
    result = tl.maximum(w_vals + b_vals, 0.0)
    tl.store(out_ptr + batch_idx * embedding_dim + e_offsets, result, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        x = x.to(torch.int64)
        out = torch.empty((x.shape[0], self.embedding_dim), device=x.device, dtype=torch.float32)
        _one_hot_linear_relu_kernel[(x.shape[0],)](
            x, self.seq[0].weight, self.seq[0].bias, out,
            self.classes, self.embedding_dim,
            BLOCK_E=512,
        )
        return out
