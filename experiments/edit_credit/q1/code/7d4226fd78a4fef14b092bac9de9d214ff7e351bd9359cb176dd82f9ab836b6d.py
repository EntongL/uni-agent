import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x, weight, bias, out,
                                 embedding_dim,
                                 BLOCK_E: tl.constexpr):
    batch_idx = tl.program_id(0)
    # x is integer index for this batch element
    idx = tl.load(x + batch_idx)
    # one_hot then linear: result = weight[idx, :] * 1 + bias, then ReLU
    # weight shape: (embedding_dim, classes) as in nn.Linear
    # nn.Linear computes: x @ weight.T + bias
    # one_hot(x) is (batch, classes), so result = one_hot @ weight.T + bias
    # = weight[idx, :] + bias  (since one_hot selects row idx)
    # weight in nn.Linear is (out_features, in_features) = (embedding_dim, classes)
    # so weight[idx, :] gives the row of weight corresponding to input class idx
    # Actually: one_hot @ weight.T where one_hot is (1, classes) and weight.T is (classes, embedding_dim)
    # = sum over classes: one_hot[c] * weight.T[c, :] = weight.T[idx, :] = weight[:, idx]
    # So result = weight[:, idx] + bias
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
            self.embedding_dim,
            BLOCK_E=512,
        )
        return out
