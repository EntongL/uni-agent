import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(Xp, Rp, total, BLOCK: tl.constexpr):
    # r = relu(x); elementwise over a flattened contiguous [B,H] buffer.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < total
    x = tl.load(Xp + offs, mask=m, other=0.0)
    tl.store(Rp + offs, tl.maximum(x, 0.0), mask=m)


@triton.jit
def _finalize_kernel(Xp, Op, B, H, BLOCK: tl.constexpr):
    # x = relu output of layer2 [B,H]; out[i,j] = (any_k x[i,k]>0) AND (x[i,j]>0)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < H
    base = Xp + row * H
    x = tl.load(base + offs, mask=m, other=0.0)
    pos = (x > 0) & m
    row_any = tl.max(pos.to(tl.int32), 0)
    res = (pos & (row_any > 0)).to(Op.dtype.element_ty)
    tl.store(Op + row * H + offs, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous().to(torch.float32)
        B, K = x.shape
        H = self.hidden_size
        dev = x.device

        # Linear layers computed with the framework GEMM (bit-match reference).
        z1 = self.fc1(x)          # [B,H] pre-relu
        z2 = self.fc2(z1)         # [B,H] pre-relu (relu applied inside finalize path)

        BLOCK1 = triton.next_power_of_2(B * H)
        r1 = torch.empty(B, H, dtype=torch.float32, device=dev)
        _relu_kernel[(triton.cdiv(B * H, BLOCK1),)](z1, r1, B * H, BLOCK=BLOCK1)

        z2r = torch.empty(B, H, dtype=torch.float32, device=dev)
        _relu_kernel[(triton.cdiv(B * H, BLOCK1),)](z2, z2r, B * H, BLOCK=BLOCK1)

        BLOCKH = triton.next_power_of_2(H)
        out = torch.empty(B, H, dtype=torch.bool, device=dev)
        _finalize_kernel[(B,)](z2r, out, B, H, BLOCK=BLOCKH)
        return out
