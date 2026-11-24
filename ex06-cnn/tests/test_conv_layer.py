import numpy as np
import os
import sys
import traceback
from lib.convolutions import Conv2d


def make_convs():
    """Create the input and the four convolutions the reference outputs were computed with.

    The weights are random, so the input and all four layers are always created in this order
    after seeding; otherwise they would not match the saved PyTorch outputs (*.npy).
    """
    np.random.seed(9001)
    x = np.random.rand(2, 3, 11, 11)
    convs = {
        # standard conv
        'conv': Conv2d(3, 10, (3, 3)),
        # conv with strides
        'conv_stride': Conv2d(3, 10, (3, 3), stride=(2, 2)),
        # conv with padding
        'conv_pad': Conv2d(3, 10, (3, 3), padding=(1, 1)),
        # conv with padding and strides
        'conv_stride_pad': Conv2d(3, 10, (3, 3), stride=(2, 2), padding=(1, 1)),
    }
    return x, convs


def torch_validate_conv2d(conv_name):
    x, convs = make_convs()
    conv = convs[conv_name]
    print("Check implementation for {} ... ".format(conv))
    y_torch = np.load(os.path.join(os.path.dirname(__file__), conv_name + '.npy'))
    y_pred = conv(x)
    np.testing.assert_allclose(y_pred, y_torch, rtol=1e-4,
                               err_msg="Forward pass not correct for {}".format(conv))
    print("Done")


def test_conv_plain():
    """Test convolution without stride and padding."""
    torch_validate_conv2d('conv')


def test_conv_stride():
    """Test convolution with stride."""
    torch_validate_conv2d('conv_stride')


def test_conv_pad():
    """Test convolution with padding."""
    torch_validate_conv2d('conv_pad')


def test_conv_stride_pad():
    """Test convolution with stride and padding."""
    torch_validate_conv2d('conv_stride_pad')


def test_conv_bias():
    """Test that the bias is added, once per output channel."""
    np.random.seed(9001)
    x = np.random.rand(2, 3, 11, 11)
    conv = Conv2d(3, 10, (3, 3), stride=(2, 2), padding=(1, 1))
    y_without_bias = conv(x)
    # the bias is initialised to zeros, so set it to something non-zero
    conv.b.data = np.random.rand(10, 1, 1)
    y_with_bias = conv(x)
    np.testing.assert_allclose(y_with_bias, y_without_bias + conv.b.data, rtol=1e-4,
                               err_msg="The bias is not added correctly in the forward pass")


def test_x_cached():
    x = np.arange(16).reshape(1, 1, 4, 4)
    conv = Conv2d(1, 1, (3, 3))
    conv(x)
    assert (conv.input_cache == x).all(), "input_cache does not hold the input"


def test_x_cached_padded():
    x = np.arange(16).reshape(1, 1, 4, 4)
    conv_pad = Conv2d(1, 1, (3, 3), padding=(1, 1))
    conv_pad(x)
    x_padded = np.array([[[[0, 0, 0, 0, 0, 0],
                           [0, 0, 1, 2, 3, 0],
                           [0, 4, 5, 6, 7, 0],
                           [0, 8, 9, 10, 11, 0],
                           [0, 12, 13, 14, 15, 0],
                           [0, 0, 0, 0, 0, 0]]]])

    assert (conv_pad.input_cache == x_padded).all(), "input_cache does not hold the padded input"


if __name__ == '__main__':
    # Run every test, even after a failure, so you can see which steps already work.
    tests = [test_conv_plain, test_conv_stride, test_conv_pad, test_conv_stride_pad,
             test_conv_bias, test_x_cached, test_x_cached_padded]
    results = []
    for test in tests:
        print("\n=== {} ===".format(test.__name__))
        try:
            test()
            results.append((test.__name__, "passed"))
        except Exception as e:
            traceback.print_exc()
            results.append((test.__name__, "FAILED: {}: {}".format(
                type(e).__name__, str(e).strip().splitlines()[0] if str(e).strip() else "")))

    print("\n=== Summary ===")
    for name, result in results:
        print("{:22s} {}".format(name, result))
    n_failed = sum(not result.startswith("passed") for _, result in results)
    if n_failed:
        print("\n{} of {} tests failed.".format(n_failed, len(tests)))
        sys.exit(1)
    print('\nTests complete.')
