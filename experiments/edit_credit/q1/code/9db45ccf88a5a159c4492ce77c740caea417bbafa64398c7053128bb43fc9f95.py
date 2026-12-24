import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(x_ptr, weight_ptr, bias_ptr, mean_ptr, var_ptr, out_ptr,
               num_features, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements = batch * num_features * H * W * D
    # x shape: (batch, num_features, H, W, D)
    # We process a flat 1D index space.
    # Each program handles a chunk of the flat array.
    # The feature index for a flat element:
    #   flat = ((b * num_features + c) * H * W + h * W + w) * D + d
    #   c = (flat // (H*W*D)) % num_features
    # H*W*D = 32*32*32 = 32768
    spatial = 32768  # H*W*D
    total = tl.num_programs(0)  # not used; we loop
    # Actually we use a fixed grid and loop with tl.num_programs
    # Let's just do: each program handles elements [pid*BLOCK, (pid+1)*BLOCK)
    # but we need to loop over the whole tensor.
    # Use the pattern: grid of 256 programs, each loops.
    # total_elements = batch * num_features * spatial
    # We don't know batch here, so pass it.
    # Let me restructure: pass total_elements.
    pass


@triton.jit
def _bn_kernel_v2(x_ptr, weight_ptr, bias_ptr, mean_ptr, var_ptr, out_ptr,
                  num_features, total_elements, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    spatial = 32768  # H*W*D = 32*32*32
    # Each program processes a strided set of blocks
    for offset in range(pid * BLOCK, total_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        # feature index: c = (idx // spatial) % num_features
        c = (idx // spatial) % num_features
        w = tl.load(weight_ptr + c, mask=mask, other=1.0)
        b = tl.load(bias_ptr + c, mask=mask, other=0.0)
        m = tl.load(mean_ptr + c, mask=mask, other=0.0)
        v = tl.load(var_ptr + c, mask=mask, other=1.0)
        # Reference computation:
        # x = x * w
        # x = x + b
        # x = x * m
        # x = x / sqrt(v + eps)
        # x = x * w
        # x = x + b
        x = x * w
        x = x + b
        x = x * m
        x = x / tl.sqrt(v + eps)
        x = x * w
        x = x + b
        tl.store(out_ptr + idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.batch_norm = nn.BatchNorm3d(num_features)
        self.num_features = num_features
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _bn_kernel_v2[grid](
            x, self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            out, self.num_features, total_elements, self.eps,
            BLOCK=BLOCK,
        )
        return out
