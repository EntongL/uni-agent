import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                                classes, embedding_dim,
                                BLOCK_EMB: tl.constexpr):
    # Each program handles one batch element
    batch_idx = tl.program_id(0)
    # Load the class index for this batch element
    cls_idx = tl.load(x_ptr + batch_idx)
    # Load the weight column for this class: weight shape is (embedding_dim, classes)
    # We need weight[:, cls_idx] which is a vector of size embedding_dim
    # Compute output = ReLU(weight[:, cls_idx] * 1.0 + bias)
    # Since one_hot gives a one-hot vector, the linear output is just the column
    emb_offsets = tl.arange(0, BLOCK_EMB)
    emb_mask = emb_offsets < embedding_dim
    # Load weight column: weight is (embedding_dim, classes), so weight[emb, cls]
    w = tl.load(weight_ptr + emb_offsets * classes + cls_idx, mask=emb_mask, other=0.0)
    # Load bias
    b = tl.load(bias_ptr + emb_offsets, mask=emb_mask, other=0.0)
    # Linear + ReLU
    result = tl.maximum(w + b, 0.0)
    # Store to output: out shape is (batch_size, embedding_dim)
    tl.store(out_ptr + batch_idx * embedding_dim + emb_offsets, result, mask=emb_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        # Create parameters matching the reference Sequential(Linear, ReLU)
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        x = x.to(torch.float32)
        out = torch.empty((x.shape[0], self.embedding_dim), device=x.device, dtype=torch.float32)
        BLOCK_EMB = triton.next_power_of_2(self.embedding_dim)
        _one_hot_linear_relu_kernel[(x.shape[0],)](
            x, self.linear.weight, self.linear.bias, out,
            self.classes, self.embedding_dim,
            BLOCK_EMB=BLOCK_EMB,
        )
        return out
