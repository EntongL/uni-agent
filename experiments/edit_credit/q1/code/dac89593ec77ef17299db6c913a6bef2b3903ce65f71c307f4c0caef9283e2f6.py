import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, Sum, SqSum, N, BLOCK: tl.constexpr):
    # Each program handles one channel (C). N = H*W elements per channel.
    c = tl.program_id(0)
    base = c * N
    total = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
        sq += tl.sum(v * v)
    tl.store(Sum + c, total)
    tl.store(SqSum + c, sq)


@triton.jit
def _bn_apply_kernel(X, Out, Sum, SqSum, Weight, Bias, N, C1, C2, BLOCK: tl.constexpr):
    # Each program handles one (channel, spatial-tile).
    # Channels 0..C1-1 come from x1, channels C1..C1+C2-1 come from x2.
    pid = tl.program_id(0)
    c = tl.program_id(1)
    if c < C1:
        src = X
        w = Weight
        b = Bias
        out_c = c
        nchan = C1
    else:
        src = X + (C1 * N)  # x2 base offset (x2 passed as separate tensor)
        w = Weight + C1
        b = Bias + C1
        out_c = c
        nchan = C1
    # Determine source channel index within its own tensor
    if c < C1:
        src_c = c
    else:
        src_c = c - C1
    base = src_c * N
    s = tl.load(Sum + src_c)
    sq = tl.load(SqSum + src_c)
    mean = s / N
    var = sq / N - mean * mean
    rstd = tl.rsqrt(var + 1e-5)
    wt = tl.load(w + src_c)
    bt = tl.load(b + src_c)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(src + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * wt + bt
        tl.store(Out + (out_c * N) + idx, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self._bufs = {}

    def _params(self, x1, x2):
        dev = x1.device
        c1 = self.num_features1
        c2 = self.num_features2
        key = dev
        if key not in self._bufs:
            self._bufs[key] = {
                'sum1': torch.empty(c1, device=dev, dtype=torch.float32),
                'sq1': torch.empty(c1, device=dev, dtype=torch.float32),
                'sum2': torch.empty(c2, device=dev, dtype=torch.float32),
                'sq2': torch.empty(c2, device=dev, dtype=torch.float32),
            }
        return self._bufs[key]

    def forward(self, x1, x2):
        c1 = self.num_features1
        c2 = self.num_features2
        B, _, H, W = x1.shape
        N = H * W
        bufs = self._params(x1, x2)

        # Compute stats for x1
        _bn_stats_kernel[(c1,)](x1, bufs['sum1'], bufs['sq1'], N, BLOCK=1024)
        # Compute stats for x2
        _bn_stats_kernel[(c2,)](x2, bufs['sum2'], bufs['sq2'], N, BLOCK=1024)

        out = torch.empty((B, c1 + c2, H, W), device=x1.device, dtype=x1.dtype)

        # Build combined weight/bias and combined sum/sqsum for the apply kernel
        # We pass x1 as X and use C1 to switch to x2; but apply kernel needs both.
        # Simpler: launch apply twice, once for x1 channels, once for x2 channels.
        BLOCK = 1024
        spatial_tiles = (N + BLOCK - 1) // BLOCK
        # x1 -> out channels [0, c1)
        _bn_apply_x1[(c1, spatial_tiles)](
            x1, out, bufs['sum1'], bufs['sq1'],
            self.bn1.weight, self.bn1.bias, N, BLOCK=BLOCK)
        # x2 -> out channels [c1, c1+c2)
        _bn_apply_x2[(c2, spatial_tiles)](
            x2, out, bufs['sum2'], bufs['sq2'],
            self.bn2.weight, self.bn2.bias, N, c1, BLOCK=BLOCK)
        return out


@triton.jit
def _bn_apply_x1(X, Out, Sum, SqSum, Weight, Bias, N, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    tile = tl.program_id(1)
    base = c * N
    s = tl.load(Sum + c)
    sq = tl.load(SqSum + c)
    mean = s / N
    var = sq / N - mean * mean
    rstd = tl.rsqrt(var + 1e-5)
    wt = tl.load(Weight + c)
    bt = tl.load(Bias + c)
    off = tile * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    v = tl.load(X + base + off, mask=mask, other=0.0).to(tl.float32)
    y = (v - mean) * rstd * wt + bt
    tl.store(Out + (c * N) + off, y.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _bn_apply_x2(X, Out, Sum, SqSum, Weight, Bias, N, C1, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    tile = tl.program_id(1)
    base = c * N
    s = tl.load(Sum + c)
    sq = tl.load(SqSum + c)
    mean = s / N
    var = sq / N - mean * mean
    rstd = tl.rsqrt(var + 1e-5)
    wt = tl.load(Weight + c)
    bt = tl.load(Bias + c)
    off = tile * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    v = tl.load(X + base + off, mask=mask, other=0.0).to(tl.float32)
    y = (v - mean) * rstd * wt + bt
    tl.store(Out + ((C1 + c) * N) + off, y.to(Out.dtype.element_ty), mask=mask)
