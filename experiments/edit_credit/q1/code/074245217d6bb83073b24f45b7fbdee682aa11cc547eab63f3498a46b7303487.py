import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self.classes = classes
        self.embedding_dim = embedding_dim

    def forward(self, x):
        batch_size = x.shape[0]
        device = x.device

        onehot = torch.empty((batch_size, self.classes), device=device, dtype=torch.float32)
        _one_hot_kernel[(batch_size,)](x, onehot, self.classes)

        lin = self.seq[0]
        out = torch.empty((batch_size, self.embedding_dim), device=device, dtype=torch.float32)
        _relu_linear_kernel[(batch_size,)](
            onehot,
            lin.weight,
            lin.bias,
            out,
            self.classes,
            self.embedding_dim,
        )
        return out


@triton.jit
def _one_hot_kernel(x_ptr, out_ptr, num_classes):
    pid = tl.program_id(0)
    val = tl.load(x_ptr + pid)
    col = tl.arange(0, 16)
    onehot = (col == val).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + pid * num_classes + col, onehot)


@triton.jit
def _relu_linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr, num_classes, embedding_dim):
    pid = tl.program_id(0)
    # one-hot row: exactly one class is active, so the linear output for this
    # batch element is ReLU(W[active_class, :] + bias).
    val = tl.argmax(x_ptr + pid * num_classes + tl.arange(0, 16))
    d = tl.arange(0, 512)
    dmask = d < embedding_dim
    w = tl.load(w_ptr + val * embedding_dim + d, mask=dmask, other=0.0)
    b = tl.load(b_ptr + d, mask=dmask, other=0.0)
    res = tl.maximum(w + b, 0.0)
    tl.store(out_ptr + pid * embedding_dim + d, res, mask=dmask)
