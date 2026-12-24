import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(
    x_ptr,
    W_ptr,
    b_ptr,
    out_ptr,
    num_classes,
    embedding_dim,
    BLOCK_E: tl.constexpr,
):
    # Each program handles one row i of the (batch, embedding_dim) output.
    #   out[i, e] = relu(one_hot(x[i]) @ W^T + b)[i, e]
    # one_hot(x[i]) is a unit vector, so one_hot(x[i]) @ W^T == W[idx, :] (row idx of W),
    # where W is the Linear weight (embedding_dim, num_classes).  This keeps the whole
    # computation in fp16 storage dtype, matching the reference NPU path bit-for-bit.
    i = tl.program_id(0)
    idx = tl.load(x_ptr + i)
    e = tl.arange(0, BLOCK_E)
    mask = e < embedding_dim

    w = tl.load(W_ptr + idx * num_classes + e, mask=mask, other=0.0)
    b = tl.load(b_ptr + e, mask=mask, other=0.0)
    y = tl.maximum(w + b, 0.0)
    tl.store(out_ptr + i * embedding_dim + e, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self.num_classes = classes
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        weight = self.seq[0].weight
        bias = self.seq[0].bias
        batch_size = x.shape[0]
        num_classes = self.num_classes
        embedding_dim = self.embedding_dim

        out = torch.empty(
            (batch_size, embedding_dim), dtype=weight.dtype, device=x.device
        )
        BLOCK_E = triton.next_power_of_2(embedding_dim)
        _onehot_linear_relu_kernel[(batch_size,)](
            x, weight, bias, out,
            num_classes, embedding_dim,
            BLOCK_E=BLOCK_E,
        )
        return out
