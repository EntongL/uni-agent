import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fwd(Xptr, Wptr, Bptr, Op, M, IN,
             BLOCK_M: tl.constexpr, BLOCK_IN: tl.constexpr):
    half = IN // 2
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_rows = rows < M
    cols = tl.arange(0, BLOCK_IN)
    xv = tl.load(Xptr + rows[:, None] * IN + cols[None, :], mask=mask_rows[:, None], other=0.0)
    xs = tl.sin(xv)
    oc = tl.arange(0, half)
    wf = tl.load(Wptr + oc[:, None] * IN + cols[None, :])
    bf = tl.load(Bptr + oc)
    yf = tl.dot(xs, wf.to(xs.dtype)) + bf[None, :]
    ws = tl.load(Wptr + (half + oc[:, None]) * IN + cols[None, :])
    bs = tl.load(Bptr + half + oc)
    ys = tl.dot(xs, ws.to(xs.dtype)) + bs[None, :]
    result = yf * tl.sigmoid(ys)
    tl.store(Op + rows[:, None] * half + oc[None, :], result.to(Op.dtype.element_ty), mask=mask_rows[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        inp = x.to(torch.float32)
        out_shape = (inp.shape[0], self.in_features // 2)
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        M, IN = inp.shape
        BLOCK_IN = IN
        BLOCK_M = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _glu_fwd[grid](inp, self.dense.weight, self.dense.bias, out, M, IN,
                       BLOCK_M=BLOCK_M, BLOCK_IN=BLOCK_IN, num_warps=4)
        return out
