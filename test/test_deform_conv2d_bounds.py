import pytest
import torch
from torchvision import ops


@pytest.mark.parametrize("use_mask", (False, True))
def test_deform_conv2d_valid_finite_offsets(use_mask):
    # Positive control: finite zero offsets produce exact forward sum and finite
    # gradients, interior and strictly out-of-domain finite coordinates match
    # expected outputs and derivatives, and boundary coordinates remain finite.
    x_ctrl = torch.ones(1, 1, 8, 8, requires_grad=True)
    w_ctrl = torch.ones(1, 1, 3, 3, requires_grad=True)
    off_ctrl = torch.zeros(1, 18, 8, 8, requires_grad=True)
    mask_ctrl = torch.ones(1, 9, 8, 8, requires_grad=True) if use_mask else None
    bias_ctrl = torch.zeros(1, requires_grad=True)

    finite_out = ops.deform_conv2d(x_ctrl, off_ctrl, w_ctrl, bias_ctrl, stride=1, padding=(1, 1), mask=mask_ctrl)
    assert finite_out.sum().item() == 484.0
    finite_out.sum().backward()
    assert torch.isfinite(x_ctrl.grad).all()
    assert torch.isfinite(w_ctrl.grad).all()
    assert torch.isfinite(off_ctrl.grad).all()
    assert bias_ctrl.grad.item() == 64.0
    if use_mask:
        assert torch.isfinite(mask_ctrl.grad).all()

    x = torch.tensor([[[[5.0]]]], requires_grad=True)
    weight = torch.ones(1, 1, 1, 1, requires_grad=True)
    mask = torch.ones(1, 1, 1, 1, requires_grad=True) if use_mask else None

    for (oy, ox), expected_out, expected_grad in (
        ((-0.5, 0.0), 2.5, (5.0, -2.5)),
        ((0.0, -0.5), 2.5, (-2.5, 5.0)),
        ((-0.75, 0.0), 1.25, (5.0, -1.25)),
        ((0.0, -0.75), 1.25, (-1.25, 5.0)),
        ((0.5, 0.0), 2.5, (-5.0, -2.5)),
        ((0.0, 0.5), 2.5, (-2.5, -5.0)),
        ((-1.25, 0.0), 0.0, (0.0, 0.0)),
        ((0.0, -1.25), 0.0, (0.0, 0.0)),
        ((1.0, 0.0), 0.0, (0.0, 0.0)),
        ((0.0, 1.0), 0.0, (0.0, 0.0)),
    ):
        offset = torch.tensor([[[[oy]], [[ox]]]], requires_grad=True)
        out = ops.deform_conv2d(x, offset, weight, stride=1, padding=0, mask=mask)
        assert out.item() == expected_out
        out.sum().backward()
        assert offset.grad[0, 0, 0, 0].item() == expected_grad[0]
        assert offset.grad[0, 1, 0, 0].item() == expected_grad[1]
        x.grad.zero_()
        weight.grad.zero_()
        if use_mask:
            mask.grad.zero_()

    for oy, ox in ((-1.0, 0.0), (0.0, -1.0)):
        offset = torch.tensor([[[[oy]], [[ox]]]], requires_grad=True)
        out = ops.deform_conv2d(x, offset, weight, stride=1, padding=0, mask=mask)
        assert out.item() == 0.0
        out.sum().backward()
        assert x.grad.item() == 0.0
        assert weight.grad.item() == 0.0
        assert torch.isfinite(offset.grad).all()
        if use_mask:
            assert mask.grad.item() == 0.0
        x.grad.zero_()
        weight.grad.zero_()
        if use_mask:
            mask.grad.zero_()


@pytest.mark.parametrize(
    "case",
    (
        "all_nan",
        "y_only_nan",
        "x_only_nan",
        "y_only_pos_inf",
        "y_only_neg_inf",
        "x_only_pos_inf",
        "x_only_neg_inf",
        "huge_finite",
    ),
)
@pytest.mark.parametrize("use_mask", (False, True))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_deform_conv2d_invalid_nonfinite_offsets(case, use_mask, dtype):
    # Non-finite and out-of-range offsets must be rejected before any
    # float-to-int conversion in forward (bilinear_interpolate) and backward
    # (get_coordinate_weight, deformable_col2im_kernel, bilinear_interpolate).
    x = torch.ones(1, 1, 8, 8, dtype=dtype, requires_grad=True)
    weight = torch.ones(1, 1, 3, 3, dtype=dtype, requires_grad=True)
    offset_data = torch.zeros(1, 18, 8, 8, dtype=dtype)
    if case == "all_nan":
        offset_data.fill_(float("nan"))
    elif case == "y_only_nan":
        offset_data[:, 0::2].fill_(float("nan"))
    elif case == "x_only_nan":
        offset_data[:, 1::2].fill_(float("nan"))
    elif case == "y_only_pos_inf":
        offset_data[:, 0::2].fill_(float("inf"))
    elif case == "y_only_neg_inf":
        offset_data[:, 0::2].fill_(float("-inf"))
    elif case == "x_only_pos_inf":
        offset_data[:, 1::2].fill_(float("inf"))
    elif case == "x_only_neg_inf":
        offset_data[:, 1::2].fill_(float("-inf"))
    elif case == "huge_finite":
        offset_data[:, 0::2].fill_(1e20)
        offset_data[:, 1::2].fill_(-1e20)
    offset = offset_data.detach().requires_grad_(True)
    mask = torch.ones(1, 9, 8, 8, dtype=dtype, requires_grad=True) if use_mask else None
    bias = torch.zeros(1, dtype=dtype, requires_grad=True)

    out = ops.deform_conv2d(x, offset, weight, bias, stride=1, padding=(1, 1), mask=mask)
    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))

    out.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.equal(x.grad, torch.zeros_like(x))
    assert torch.isfinite(weight.grad).all() and torch.equal(weight.grad, torch.zeros_like(weight))
    assert torch.isfinite(offset.grad).all() and torch.equal(offset.grad, torch.zeros_like(offset))
    assert torch.isfinite(bias.grad).all() and bias.grad.item() == float(out.numel())
    if use_mask:
        assert torch.isfinite(mask.grad).all() and torch.equal(mask.grad, torch.zeros_like(mask))


@pytest.mark.parametrize("use_mask", (False, True))
def test_deform_conv2d_mixed_non_finite_offsets(use_mask):
    x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4).requires_grad_(True)
    weight = torch.ones(1, 1, 1, 1, requires_grad=True)
    offset = torch.zeros(1, 2, 4, 4)
    offset[0, 0, 0, 1] = float("nan")
    offset[0, 1, 1, 0] = float("inf")
    offset[0, 0, 2, 2] = float("-inf")
    offset = offset.detach().requires_grad_(True)
    mask = torch.ones(1, 1, 4, 4, requires_grad=True) if use_mask else None

    out = ops.deform_conv2d(x, offset, weight, stride=1, padding=0, mask=mask)
    assert torch.isfinite(out).all()
    assert out[0, 0, 0, 0].item() == 0.0
    assert out[0, 0, 0, 2].item() == 2.0
    assert out[0, 0, 0, 1].item() == 0.0
    assert out[0, 0, 1, 0].item() == 0.0
    assert out[0, 0, 2, 2].item() == 0.0

    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(weight.grad).all()
    assert torch.isfinite(offset.grad).all()
    assert offset.grad[0, :, 0, 1].abs().sum().item() == 0.0
    assert offset.grad[0, :, 1, 0].abs().sum().item() == 0.0
    assert offset.grad[0, :, 2, 2].abs().sum().item() == 0.0
    if use_mask:
        assert torch.isfinite(mask.grad).all()
        assert mask.grad[0, 0, 0, 1].item() == 0.0
        assert mask.grad[0, 0, 1, 0].item() == 0.0
        assert mask.grad[0, 0, 2, 2].item() == 0.0
