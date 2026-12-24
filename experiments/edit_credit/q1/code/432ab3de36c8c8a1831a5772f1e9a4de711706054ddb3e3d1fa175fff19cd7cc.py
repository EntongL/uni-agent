import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(idx_ptr, x_ptr, batch_size, classes,
                    BR: tl.constexpr, BC: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BR + tl.arange(0, BR)
    cols = pid_c * BC + tl.arange(0, BC)
    rmask = rows < batch_size
    cmask = cols < classes
    idx = tl.load(idx_ptr + rows, mask=rmask, other=-1)
    eq = (idx[:, None] == cols[None, :]).to(tl.float32)
    tl.store(x_ptr + rows[:, None] * classes + cols[None, :], eq,
             mask=rmask[:, None] & cmask[None, :])


@triton.jit
def _matvec_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        batch_size, classes, embed_dim,
                        BR: tl.constexpr, BE: tl.constexpr):
    # out[i, j] = relu( sum_c X[i,c]*W[c,j] + b[j] ); W row-major [classes, embed_dim]
    pid = tl.program_id(0)
    i = pid * BR + tl.arange(0, BR)
    j = tl.arange(0, BE)
    m = (i[:, None] < batch_size) & (j[None, :] < embed_dim)
    c = tl.arange(0, classes)
    xb = tl.load(x_ptr + i[:, None] * classes + c[None, :], mask=i[:, None] < batch_size, other=0.0)
    wb = tl.load(w_ptr + c[:, None] * embed_dim + j[None, :], mask=j[None, :] < embed_dim, other=0.0)
    acc = tl.sum(xb[:, :, None] * wb[None, :, :], axis=1)
    bias = tl.load(b_ptr + j, mask=j < embed_dim, other=0.0)
    out = tl.maximum(acc + bias[None, :], 0.0)
    tl.store(out_ptr + i[:, None] * embed_dim + j[None, :], out, mask=m)


def _linear_param(mod):
    return mod[0].weight if isinstance(mod, nn.Sequential) else mod.weight


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        device = x.device
        B = x.shape[0]
        C = self.classes if hasattr(self, 'classes') else self.seq[0].in_features
        E = self.seq[0].out_features
        W = _linear_param(self.seq).to(torch.float32)
        b = self.seq[0].bias.to(torch.float32)
        X = torch.empty((B, C), device=device, dtype=torch.float32)
        out = torch.empty((B, E), device=device, dtype=torch.float32)
        _one_hot_kernel[(B, C)](x, X, B, C, BR=1, BC=1)
        BR = 1
        BE = 128
        _matvec_relu_kernel[(B // BR,)](X, W, b, out, B, C, E, BR=BR, BE=BE)
        return out
