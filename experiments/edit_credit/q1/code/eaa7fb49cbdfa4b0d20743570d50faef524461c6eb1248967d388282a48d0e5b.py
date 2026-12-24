import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fwd(Xptr, Wptr, Bptr, Op, M, IN,
             BLOCK_M: tl.constexpr, BLOCK_IN: tl.constexpr, HALF: tl.constexpr):
    # X: [M, IN], W: [IN, IN] (out_features=IN, in_features=IN)
    # y = sin(X) @ W.T + B -> [M, IN]
    # GLU: out[:, j] = y[:, j] * sigmoid(y[:, j + HALF]) for j in [0, HALF)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_rows = rows < M
    cols = tl.arange(0, BLOCK_IN)
    # load x: [BLOCK_M, BLOCK_IN]
    xv = tl.load(Xptr + rows[:, None] * IN + cols[None, :], mask=mask_rows[:, None], other=0.0)
    xs = tl.sin(xv).to(Wptr.dtype.element_ty)
    # compute y = xs @ W.T + B
    # W.T is [IN, IN], load as [BLOCK_IN, BLOCK_IN]
    # W[i, j] -> W.T[j, i], so W.T[cols, cols] = W[cols, cols].T
    # load W transposed: W.T[j, i] = W[i, j]
    wt = tl.load(Wptr + cols[None, :] * IN + cols[:, None])  # [BLOCK_IN, BLOCK_IN] = W.T
    bv = tl.load(Bptr + cols)
    y = tl.dot(xs, wt) + bv[None, :]  # [BLOCK_M, BLOCK_IN]
    # now y has both halves. We need y[:, :HALF] and y[:, HALF:]
    # store y to a temp buffer, then read back? No, let's just compute GLU directly.
    # We can't easily index into y with arbitrary offsets in Triton.
    # Alternative: compute the two halves separately.
    # Actually, let's just store the full y and do GLU in a second kernel.
    # For now, store y to Op (which is [M, IN]) and do GLU in a separate step.
    # But Op is [M, HALF]. Let me change approach: store y to a temp, then GLU.
    # Simpler: just do two separate dots for the two halves.
    oc = tl.arange(0, HALF)
    # first half: W[0:HALF, :] -> W.T[:, 0:HALF]
    wf = tl.load(Wptr + oc[None, :] * IN + cols[:, None])  # [BLOCK_IN, HALF]
    bf = tl.load(Bptr + oc)
    yf = tl.dot(xs, wf) + bf[None, :]  # [BLOCK_M, HALF]
    # second half: W[HALF:IN, :] -> W.T[:, HALF:IN]
    ws = tl.load(Wptr + (HALF + oc[None, :]) * IN + cols[:, None])  # [BLOCK_IN, HALF]
    bs = tl.load(Bptr + HALF + oc)
    ys = tl.dot(xs, ws) + bs[None, :]  # [BLOCK_M, HALF]
    result = yf * tl.sigmoid(ys)
    tl.store(Op + rows[:, None] * HALF + oc[None, :], result.to(Op.dtype.element_ty), mask=mask_rows[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        inp = x
        half = self.in_features // 2
        out_shape = (inp.shape[0], half)
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        M, IN = inp.shape
        BLOCK_IN = IN
        BLOCK_M = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _glu_fwd[grid](inp, self.dense.weight, self.dense.bias, out, M, IN,
                       BLOCK_M=BLOCK_M, BLOCK_IN=BLOCK_IN, HALF=half, num_warps=4)
        return out
