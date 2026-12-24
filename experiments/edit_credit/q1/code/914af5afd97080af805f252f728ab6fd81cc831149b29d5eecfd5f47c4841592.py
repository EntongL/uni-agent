import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                                 batch_size, classes, embedding_dim,
                                 BLOCK_E: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_e = tl.program_id(1)

    # Load the class index for this batch element
    cls_idx = tl.load(x_ptr + pid_b)

    # Load the weight column for this class: weight is (embedding_dim, classes)
    # We need weight[:, cls_idx] which is a vector of size embedding_dim
    # Compute output = ReLU(weight @ one_hot + bias) = ReLU(weight[:, cls_idx] + bias)

    e_offsets = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offsets < embedding_dim

    # Load weight column: weight is stored as (embedding_dim, classes) in row-major
    # weight[e, c] is at weight_ptr + e * classes + c
    w = tl.load(weight_ptr + e_offsets * classes + cls_idx, mask=e_mask, other=0.0)

    # Load bias
    b = tl.load(bias_ptr + e_offsets, mask=e_mask, other=0.0)

    # Compute ReLU(w + b)
    result = tl.maximum(w + b, 0.0)

    # Store to output: out is (batch_size, embedding_dim)
    tl.store(out_ptr + pid_b * embedding_dim + e_offsets, result, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        # Match reference: Linear(classes, embedding_dim) then ReLU
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        x = x.to(torch.int32)
        batch_size = x.shape[0]
        classes = self.classes
        embedding_dim = self.embedding_dim

        out = torch.empty((batch_size, embedding_dim), device=x.device, dtype=torch.float32)

        BLOCK_E = 128
        grid = (batch_size, triton.cdiv(embedding_dim, BLOCK_E))

        _one_hot_linear_relu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            batch_size, classes, embedding_dim,
            BLOCK_E=BLOCK_E,
        )

        return out
