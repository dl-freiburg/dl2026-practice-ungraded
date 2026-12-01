"""Script to test LSTM implementation"""

import numpy as np
import torch

from lib.models import LSTM, LSTMCell


class SimpleCell(LSTMCell):
    """A simple deterministic cell with the interface of LSTMCell, so that the LSTM is tested independently of it."""

    def forward(self, x, hx=None):
        if hx is None:
            hx = self._init_hidden_state(x)
        hidden_state, cell_state = hx
        scale = torch.arange(1, self.hidden_size + 1) / self.hidden_size
        new_cell_state = 0.5 * cell_state + x.sum(dim=1, keepdim=True) * scale
        new_hidden_state = torch.tanh(new_cell_state) + 0.25 * hidden_state
        return new_hidden_state, new_cell_state

    def _init_hidden_state(self, x):
        return torch.zeros(x.shape[0], self.hidden_size), torch.zeros(x.shape[0], self.hidden_size)


def create_lstm(input_size, hidden_size):
    """Create an LSTM which uses the simple cell."""
    lstm = LSTM(input_size, hidden_size)
    lstm.lstm_cell = SimpleCell(input_size, hidden_size)
    return lstm


def create_inputs():
    """Create a sequence of shape (2, 4, 3) and an initial state of shape (2, 3), without random numbers."""
    x = torch.linspace(-1, 1, 24).reshape(2, 4, 3)
    hx = (torch.linspace(-0.5, 0.5, 6).reshape(2, 3), torch.linspace(0.5, -0.5, 6).reshape(2, 3))
    return x, hx


def assert_close(actual, expected, err_msg):
    np.testing.assert_allclose(np.asarray(actual.detach()), np.asarray(expected), rtol=1e-4, atol=1e-4,
                               err_msg=err_msg)


def test_lstm_output_shapes():
    """Test the shapes of the stacked outputs and of the last states."""
    torch.manual_seed(0)
    for seq_len in (1, 7):
        lstm = create_lstm(3, 4)
        output, (last_hidden_state, last_cell_state) = lstm(torch.rand(2, seq_len, 3))
        err_msg = f'The shape of the {{}} of the LSTM is incorrect (sequence length {seq_len})'
        np.testing.assert_equal(tuple(output.shape), (2, seq_len, 4), err_msg=err_msg.format('output'))
        np.testing.assert_equal(tuple(last_hidden_state.shape), (2, 4), err_msg=err_msg.format('last hidden state'))
        np.testing.assert_equal(tuple(last_cell_state.shape), (2, 4), err_msg=err_msg.format('last cell state'))


def test_lstm_without_initial_state():
    """Test that the LSTM applies its cell to all time steps, starting from zeros if no hidden state is given."""
    lstm = create_lstm(3, 3)
    x, _ = create_inputs()

    output, (last_hidden_state, last_cell_state) = lstm(x)

    expected_output = [[[-0.72259, -0.94944, -0.99168],
                        [-0.98425, -1.21392, -1.24534],
                        [-0.98387, -1.25897, -1.30449],
                        [-0.78533, -1.15038, -1.27393]],
                       [[0.12970, 0.25511, 0.37248],
                        [0.45967, 0.78637, 0.97171],
                        [0.82155, 1.13919, 1.23282],
                        [1.08021, 1.27592, 1.30761]]]
    expected_cell_state = [[-0.60326, -1.20652, -1.80978],
                           [1.35326, 2.70652, 4.05978]]
    assert_close(output, expected_output, 'The output of the LSTM is incorrect')
    assert_close(last_hidden_state, output[:, -1], 'The last hidden state of the LSTM is not the last output')
    assert_close(last_cell_state, expected_cell_state, 'The last cell state of the LSTM is incorrect')


def test_lstm_with_initial_state():
    """Test that the LSTM starts from the given hidden state and cell state."""
    lstm = create_lstm(3, 3)
    x, hx = create_inputs()

    output, (last_hidden_state, last_cell_state) = lstm(x, hx)

    expected_output = [[[-0.70539, -1.00735, -1.01581],
                        [-0.93101, -1.22466, -1.25124],
                        [-0.94075, -1.25827, -1.30579],
                        [-0.75202, -1.14445, -1.27362]],
                       [[0.10526, 0.18542, 0.26537],
                        [0.43291, 0.73113, 0.91310],
                        [0.80855, 1.12105, 1.21683],
                        [1.07548, 1.27105, 1.30357]]]
    expected_cell_state = [[-0.57201, -1.18777, -1.80353],
                           [1.34701, 2.68777, 4.02853]]
    assert_close(output, expected_output, 'The output of the LSTM is incorrect if an initial state is given')
    assert_close(last_hidden_state, output[:, -1], 'The last hidden state of the LSTM is not the last output')
    assert_close(last_cell_state, expected_cell_state,
                 'The last cell state of the LSTM is incorrect if an initial state is given')


def test_lstm_gradients_and_numpy_input():
    """Test that gradients reach every time step of the input and that a numpy array is accepted as input."""
    lstm = create_lstm(3, 3)
    x, _ = create_inputs()
    x.requires_grad_()

    output, _ = lstm(x)
    assert output.requires_grad, 'The output of the LSTM is not connected to its input (no gradient can flow)'
    output.sum().backward()
    gradient_per_step = x.grad.abs().sum(dim=(0, 2)).numpy()
    assert np.all(gradient_per_step > 0), \
        f'The gradient does not reach all time steps of the input, gradient per step: {gradient_per_step}'

    output_numpy, _ = lstm(x.detach().numpy())
    assert_close(output_numpy, output.detach(), 'The output of the LSTM differs if the input is a numpy array')


if __name__ == '__main__':
    test_lstm_output_shapes()
    test_lstm_without_initial_state()
    test_lstm_with_initial_state()
    test_lstm_gradients_and_numpy_input()
    print('Test complete.')
