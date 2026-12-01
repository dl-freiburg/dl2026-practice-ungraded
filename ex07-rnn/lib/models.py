"""LSTM and noise removal models."""

from typing import Tuple, Union

import numpy as np
import torch
import torch.nn as nn


class LSTMCell(nn.Module):
    """LSTM cell for a single time step.

    Args:
        input_size: Number of features of the input.
        hidden_size: Number of units of the hidden state.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        # You should define a single linear layer which takes the current input
        # and the hidden state as input, and outputs the linear transformation of all gates
        # You will chunk the output of the linear layer to four predictions
        # (candidate_cell_state, forget_gate, input_gate, output_gate) (this order is required, the tests check it)
        # during the forward propagation
        # we use hidden_size * 4 units as we can chunk/split the output later
        self.linear = nn.Linear(input_size + hidden_size, hidden_size * 4, bias=True)

    def forward(self, x: torch.Tensor, hx: Tuple[torch.Tensor, torch.Tensor] = None) \
            -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the new hidden state and the new cell state for one time step.

        Args:
            x: The input tensor with shape (batch_size, feature_dim)
            hx: The initial hidden state, optional. Is a two-tuple consisting of
                the current hidden state with shape (batch_size, hidden_size)
                the previous cell state (C_{t-1}) with shape (batch_size, hidden_size)

        Returns:
            Tuple of:
                A torch.Tensor of the new hidden state with shape (batch_size, hidden_size)
                A torch.Tensor of the current cell state (C_{t}) with shape (batch_size, hidden_size)
        """

        if hx is None:
            hx = self._init_hidden_state(x)
        hidden_state, previous_cell_state = hx

        # START TODO #############
        # compute the gating and cell update vectors. use torch cat to merge input and hidden state:
        # concatenate the input x first, then the hidden state (this order is required, the test checks it)
        # split the output into the four predictions (candidate_cell_state, forget_gate, input_gate, output_gate).
        # use torch chunk to split tensor
        # update the internal and hidden state
        # we intend you to not use any activation functions in this part of the code, but rather in the update function
        raise NotImplementedError
        # END TODO #############
        return new_hidden_state, current_cell_state

    def update_internal_state(self, forget_gate: torch.Tensor, previous_cell_state: torch.Tensor,
                              input_gate: torch.Tensor, candidate_cell_state: torch.Tensor) -> torch.Tensor:
        """
        Update the internal state based on the equation given in the slides.

        Notes:
            Here we follow the updating rules in the lecture slides, which is different from DL book.

        Args:
            forget_gate: A torch.Tensor which becomes forget gate (f_t) after passing through activation
                function with shape (batch_size, hidden_size)
            previous_cell_state: A torch.Tensor of the previous cell state (C_{t-1}) with
                shape (batch_size, hidden_size)
            input_gate: A torch.Tensor which becomes external input gate tensor (i_t)
                after passing through activation function with shape (batch_size, hidden_size)
            candidate_cell_state: A torch.Tensor which becomes candidate cell state (\tilde{C}_t) after
                passing through activation function with shape (batch_size, hidden_size)

        Returns:
            A torch.Tensor of the current cell state with shape (batch_size, hidden_size)
        """
        # START TODO #############
        # calculate the new internal state, applying the activation functions to the respective tensors
        raise NotImplementedError
        # END TODO #############
        return current_cell_state

    def update_hidden_state(self, current_cell_state: torch.Tensor,
                            output_gate: torch.Tensor) -> torch.Tensor:
        """
        Update the hidden state based on the equation given in the slides.

        Args:
            current_cell_state: A torch.Tensor of the current cell state (C_{t})
                with shape (batch_size, hidden_size)
            output_gate: A torch.Tensor which becomes output gate tensor (o_t)
                after passing through activation function with shape (batch_size, hidden_size)

        Returns:
            A torch.Tensor of the new hidden state (h_t) with shape (batch_size, hidden_size)
        """
        # START TODO #############
        # calculate the new hidden state, applying the activation functions to the respective tensors
        raise NotImplementedError
        # END TODO #############
        return new_hidden_state

    def _init_hidden_state(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the hidden state with zeros.

        Args:
            x: The input tensor with shape (batch_size, feature_dim)

        Returns:
            A two-tuple (initial_hidden_state with shape (batch_size, hidden_size),
                initial_cell_state with shape (batch_size, hidden_size)).
        """

        # START TODO #############
        # create the zeros on the same device and with the same dtype as x (for example with x.new_zeros),
        # so that this also works if the model and the data are on a GPU
        raise NotImplementedError
        # END TODO #############
        return initial_hidden_state, initial_cell_state


class LSTM(nn.Module):
    """
    Convenience class that automatically iterates over the sequence.

    Args:
        input_size: Input dimension.
        hidden_size: Hidden dimension.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.lstm_cell = LSTMCell(input_size, hidden_size)

    def forward(self, x: Union[np.ndarray, torch.Tensor], hx=None) -> \
            Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Iterate over the sequence and apply the LSTM cell.

        Args:
            x: The input tensor with shape (batch, seq_len, input_size)
            hx: The initial hidden state, optional. Is a two-tuple consisting of
                the current hidden state and the internal cell state. Both have
                shape (batch_size, hidden_size). If None, set to zero.

        Returns:
            Tuple of:
                output_stacked_hidden, the stacked output of all LSTMCells with shape (batch, seq_len, hidden_size)
                    (excluding the cell state!)
                Tuple of:
                    last_hidden_state with shape (batch_size, hidden_size)
                    last_new_internal_state with shape (batch_size, hidden_size)
        """

        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)

        # START TODO #############
        raise NotImplementedError
        # END TODO #############


class NoiseRemovalModel(nn.Module):
    """
    Model which uses LSTMs to remove noise from a noisy signal.

    Args:
        hidden_size: The number of units of the LSTM hidden state size.
        shift: The number of steps the RNN is run before its output is considered ("many-to-many shifted to the right").
    """

    def __init__(self, hidden_size: int, shift: int = 10):
        super().__init__()
        self.shift = shift
        # START TODO #############
        # Create the 2 LSTM and 1 Linear module as described in the assignment.
        # Create them in this order: self.lstm1, self.lstm2, self.linear. The output test compares exact values,
        # which depend on the order of the random weight initialization, and it expects our own LSTM class.
        raise NotImplementedError
        # END TODO #############

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of noise removal.

        This function
        1) pads the input sequence with self.shift zeros at the end,
        2) perform forward passing of the first LSTM
        3) cuts the first self.shift outputs
        4) perform forward passing of the second LSTM
        5) applies Linear layer.

        Args:
            x: The input tensor with shape (batch_size, sequence length, 1)

        Returns:
            A torch.Tensor of shape (batch_size, sequence length, 1)
        """

        # Pad input sequence x at the end (shifted many-to-many model).
        # This allows the model to see a few numbers before it has to guess
        # the noiseless output.

        # START TODO #############
        raise NotImplementedError
        # END TODO #############
