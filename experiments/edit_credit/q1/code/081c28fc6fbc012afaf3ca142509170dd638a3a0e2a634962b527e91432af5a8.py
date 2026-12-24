import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, reduction_size, total_elements,
                        BLOCK_REDUCTION: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # x shape: (batch_size, reduction_size, height, width)
    # std over dim=1 (reduction_size), keepdim=True -> (batch_size, 1, height, width)
    # result = std_x * std_x + x  (addcmul with value=1)
    # Each program handles one (batch, height, width) column of reduction_size elements
    # total_elements = batch_size * height * width columns
    col = tl.program_id(0)
    # Load the reduction_size elements for this column
    # x is contiguous: (batch, reduction, height, width)
    # column index col maps to batch = col // (height*width), hw = col % (height*width)
    # element i in reduction dim is at col * reduction_size + i ... no
    # Actually x[b, r, h, w] is at offset b*reduction*h*w + r*h*w + h*w + w
    # For a fixed (b, h, w), the reduction elements are at b*reduction*h*w + r*h*w + hw
    # stride between reduction elements = h*w
    # We need h*w. Let's pass it as a parameter or compute.
    # total_elements = batch * h * w, reduction_size = r
    # total x elements = batch * r * h * w = total_elements * reduction_size
    # stride for reduction dim = h * w = total_elements // batch
    # But we don't have batch directly. Let's just pass hw_stride.
    # Actually, let's reconsider: load all reduction_size elements with stride hw_stride
    # For simplicity, since reduction_size is small (3), just load them directly

    # Let's use a different approach: pass hw_stride
    # x offset for (b, r, h, w) = b * reduction_size * hw_stride + r * hw_stride + (h * w_width + w)
    # where hw_stride = height * width
    # col = b * hw_stride + h * w_width + w  (column index in the output)
    # reduction element r is at: (b * reduction_size + r) * hw_stride + (h * w_width + w)
    #                          = col * reduction_size + r * hw_stride ... no
    # Let me just compute: base = col, and the r-th reduction element is at
    # x_flat[(b * reduction_size + r) * hw_stride + hw] where col = b * hw_stride + hw
    # = (b * reduction_size * hw_stride + r * hw_stride + hw)
    # = col * reduction_size + r * hw_stride  ... only if col = b * hw_stride + hw
    # col * reduction_size = b * hw_stride * reduction_size + hw * reduction_size
    # that's not right either.
    # Let's just pass hw_stride and compute properly.
    # Actually simplest: since we know the full shape, let's pass hw_stride.
    # x_offset(b, r, hw) = (b * reduction_size + r) * hw_stride + hw
    # col = b * hw_stride + hw  =>  b = col // hw_stride, hw = col % hw_stride
    # x_offset = (b * reduction_size + r) * hw_stride + hw
    #           = b * reduction_size * hw_stride + r * hw_stride + hw

    # For small reduction_size, just loop
    _sum = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    _sum_sq = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    _count = tl.zeros((), dtype=x_ptr.dtype.element_ty)

    # Load all reduction elements
    # We need hw_stride. Let's compute: total x elements = total_elements * reduction_size
    # hw_stride = total_elements // batch_size, but we don't have batch_size.
    # Let's just pass it. Actually, let me restructure the kernel.
    pass


@triton.jit
def _std_addcmul_kernel_v2(x_ptr, out_ptr, reduction_size, hw_stride, total_columns,
                           BLOCK: tl.constexpr):
    # x shape: (batch, reduction, height, width), contiguous
    # x_offset(b, r, hw) = (b * reduction_size + r) * hw_stride + hw
    # col = b * hw_stride + hw
    # std over r dim, then result = std^2 + x

    col = tl.program_id(0)
    b = col // hw_stride
    hw = col % hw_stride

    # Load reduction_size elements
    # For small reduction_size, load them individually
    vals = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    mask = tl.arange(0, BLOCK) < reduction_size
    # x offset for r: (b * reduction_size + r) * hw_stride + hw
    offsets = (b * reduction_size + tl.arange(0, BLOCK)) * hw_stride + hw
    vals = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    # Compute mean and std (population std, like torch.std with default)
    # torch.std uses Bessel's correction by default (unbiased, ddof=1)
    # Wait, torch.std default is unbiased=True (ddof=1)
    # Actually, let me check: torch.std(x, dim=1) uses unbiased estimation by default
    # variance = sum((x - mean)^2) / (n - 1) for unbiased
    _mean = tl.sum(vals) / reduction_size
    diff = vals - _mean
    _var = tl.sum(diff * diff) / (reduction_size - 1)  # unbiased (ddof=1)
    _std = tl.sqrt(_var)
    _std_sq = _std * _std

    # result = std_sq + x (addcmul: std_x * std_x + 1 * x)
    # Store back to same positions
    result = _std_sq + vals
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch = x.shape[0]
        reduction = x.shape[1]
        hw_stride = x.shape[2] * x.shape[3]
        total_columns = batch * hw_stride

        BLOCK = 4  # power of 2 >= reduction_size
        grid = (total_columns,)
        _std_addcmul_kernel_v2[grid](
            x, out, reduction, hw_stride, total_columns,
            BLOCK=BLOCK,
        )
        return out
