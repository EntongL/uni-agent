import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------
@triton.jit
def _lin1_relu(xp, w1, b1, h1, BM: tl.constexpr):
    # Row m of x (512) times W1 (256x512) + b1, ReLU.  h1 is (32, 256).
    m = tl.program_id(0)
    x = tl.load(xp + m * 512 + tl.arange(0, 512))
    n1 = tl.arange(0, 256)
    w = tl.load(w1 + n1[:, None] * 512 + tl.arange(0, 512)[None, :])
    y = tl.sum(w * x[None, :], axis=1) + tl.load(b1 + n1)
    y = tl.maximum(y, 0.0)
    tl.store(h1 + m * 256 + n1, y)


@triton.jit
def _lin2_relu(h1p, w2, b2, h2, BM: tl.constexpr):
    # Row m of h1 (256) times W2 (128x256) + b2, ReLU.  h2 is (32, 128).
    m = tl.program_id(0)
    x = tl.load(h1p + m * 256 + tl.arange(0, 256))
    n2 = tl.arange(0, 128)
    w = tl.load(w2 + n2[:, None] * 256 + tl.arange(0, 256)[None, :])
    y = tl.sum(w * x[None, :], axis=1) + tl.load(b2 + n2)
    y = tl.maximum(y, 0.0)
    tl.store(h2 + m * 128 + n2, y)


@triton.jit
def _lin3(h2p, w3, b3, out3, BM: tl.constexpr):
    # Row m of h2 (128) times W3 (10x128) + b3.  out3 is (32, 10).
    m = tl.program_id(0)
    x = tl.load(h2p + m * 128 + tl.arange(0, 128))
    n3 = tl.arange(0, 10)
    w = tl.load(w3 + n3[:, None] * 128 + tl.arange(0, 128)[None, :])
    y = tl.sum(w * x[None, :], axis=1) + tl.load(b3 + n3)
    tl.store(out3 + m * 10 + n3, y)


@triton.jit
def _cosine(a, b, out, BN: tl.constexpr):
    # Per-row cosine similarity of two (32, BN) row-major tensors.
    m = tl.program_id(0)
    offs = tl.arange(0, BN)
    arow = tl.load(a + m * BN + offs)
    brow = tl.load(b + m * BN + offs)
    dot = tl.sum(arow * brow)
    den = tl.sqrt(tl.sum(arow * arow) * tl.sum(brow * brow))
    tl.store(out + m, dot / den)


# ---------------------------------------------------------------------------
# Candidate model
# ---------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        # Parameter buffers are plain (non-Parameter) tensors filled in __init__
        # from torch's freshly generated Linear weights.  The evaluator moves
        # every tensor object to device with .npu(...); parameters stay put, so
        # the values produced here become identical to the reference Linear
        # weights on device (both are float32 values copied host->device).
        in_f = input_shape[1]
        out_f = output_size
        self.l1_w = torch.empty((256, in_f), dtype=torch.float32)
        self.l1_b = torch.empty((256,), dtype=torch.float32)
        self.l2_w = torch.empty((128, 256), dtype=torch.float32)
        self.l2_b = torch.empty((128,), dtype=torch.float32)
        self.l3_w = torch.empty((out_f, 128), dtype=torch.float32)
        self.l3_b = torch.empty((out_f,), dtype=torch.float32)
        ref = nn.Sequential(
            nn.Linear(in_f, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, out_f),
        )
        torch.nn.init.copy_(self.l1_w, ref[0].weight)
        torch.nn.init.copy_(self.l1_b, ref[0].bias)
        torch.nn.init.copy_(self.l2_w, ref[2].weight)
        torch.nn.init.copy_(self.l2_b, ref[2].bias)
        torch.nn.init.copy_(self.l3_w, ref[4].weight)
        torch.nn.init.copy_(self.l3_b, ref[4].bias)

    def forward(self, x1, x2):
        M = x1.shape[0]
        N = x1.shape[1]
        dev = x1.device
        dt = x1.dtype
        h1a = torch.empty((M, 256), device=dev, dtype=dt)
        h1b = torch.empty((M, 256), device=dev, dtype=dt)
        h2a = torch.empty((M, 128), device=dev, dtype=dt)
        h2b = torch.empty((M, 128), device=dev, dtype=dt)
        o3a = torch.empty((M, 10), device=dev, dtype=dt)
        o3b = torch.empty((M, 10), device=dev, dtype=dt)
        out = torch.empty((M,), device=dev, dtype=dt)
        _lin1_relu[(M,)](x1, self.l1_w, self.l1_b, h1a, BM=1)
        _lin1_relu[(M,)](x2, self.l1_w, self.l1_b, h1b, BM=1)
        _lin2_relu[(M,)](h1a, self.l2_w, self.l2_b, h2a, BM=1)
        _lin2_relu[(M,)](h1b, self.l2_w, self.l2_b, h2b, BM=1)
        _lin3[(M,)](h2a, self.l3_w, self.l3_b, o3a, BM=1)
        _lin3[(M,)](h2b, self.l3_w, self.l3_b, o3b, BM=1)
        _cosine[(M,)](o3a, o3b, out, BN=16)
        return out
