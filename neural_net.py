"""
Multi-layer neural network wrapper (`NeuralNetwork`) supporting both standard
multi-layer perceptrons (`arch="mlp"`) and residual networks (`arch="resnet"`).

Flattens all layer parameters and gradients into a single 1D vector `theta` so
the existing Part 1 `sgd` and `rmsprop` optimizers can train deep models directly.
"""

from typing import List, Tuple
import numpy as np
from SoftMax import add_bias, softmax_loss, softmax_accuracy
from layers import DenseLayer, ResidualBlock


class NeuralNetwork:
    """
    L-layer neural network ending with a bias-augmented Softmax cross-entropy head:
      - Layer 0: DenseLayer(d -> n_hid) projects input features to hidden width
      - Layers 1 .. L-2: either DenseLayer(n_hid -> n_hid) or ResidualBlock(n_hid)
      - Output head: add_bias(H_{L-2}) -> W_out (shape (n_hid + 1, l)) -> Softmax loss
    """

    def __init__(
        self,
        d_in: int,
        n_classes: int,
        hidden_dim: int = 32,
        num_hidden_layers: int = 3,
        arch: str = "mlp",
        activation: str = "tanh",
        seed: int = 42,
    ):
        """
        Construct the hidden layer stack and Softmax output weight matrix.

        Args:
            d_in (int): Raw input feature dimension (without bias row).
            n_classes (int): Number of target classes `l`.
            hidden_dim (int, optional): Width `n_hid` of hidden layers. Defaults to 32.
            num_hidden_layers (int, optional): Number of hidden layers/blocks `L - 1`
                before the Softmax head (must be >= 1). Defaults to 3.
            arch (str, optional): Hidden architecture type, either `"mlp"` (all
                DenseLayer) or `"resnet"` (initial DenseLayer projection followed by
                `num_hidden_layers - 1` ResidualBlocks). Defaults to `"mlp"`.
            activation (str, optional): Hidden activation (`"tanh"` or `"relu"`).
                Defaults to `"tanh"`.
            seed (int, optional): Random seed for reproducible initialization.
                Defaults to 42.

        Raises:
            ValueError: If `num_hidden_layers < 1` or `arch` is invalid.
        """
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be at least 1.")

        self.d_in = d_in
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        self.arch = arch.strip().lower()
        self.activation = activation

        rng = np.random.default_rng(seed)
        self.layers: List[object] = []

        # Layer 0 projects raw features (d_in, m) -> (hidden_dim, m)
        self.layers.append(DenseLayer(d_in, hidden_dim, activation=activation, rng=rng))

        # Subsequent hidden layers map (hidden_dim, m) -> (hidden_dim, m)
        for _ in range(num_hidden_layers - 1):
            if self.arch == "mlp":
                self.layers.append(DenseLayer(hidden_dim, hidden_dim, activation=activation, rng=rng))
            elif self.arch == "resnet":
                self.layers.append(ResidualBlock(hidden_dim, activation=activation, rng=rng))
            else:
                raise ValueError(f"Unsupported architecture '{arch}'. Expected 'mlp' or 'resnet'.")

        # Output Softmax weights include +1 row for bias (matching Part 1 SoftMax.py)
        self.W_out: np.ndarray = rng.normal(0.0, 0.05, size=(hidden_dim + 1, n_classes))

    def count_parameters(self) -> int:
        """
        Count total trainable scalar parameters across all hidden layers and W_out.

        Returns:
            int: Total number of scalar weights and biases.
        """
        return sum(layer.param_size() for layer in self.layers) + self.W_out.size

    def pack_params(self) -> np.ndarray:
        """
        Flatten all network weights and biases into a single 1D parameter vector
        `theta` of shape `(P, 1)` compatible with Part 1 `sgd` and `rmsprop`.

        Returns:
            theta (np.ndarray, shape (P, 1)): Concatenated parameter column vector.
        """
        parts = []
        for layer in self.layers:
            if isinstance(layer,DenseLayer):
                # Append every element of W (row-major) followed by every element of b
                parts.append(layer.W.ravel())
                parts.append(layer.b.ravel())
            elif isinstance(layer, ResidualBlock):
                #Append every element of W1 (row-major) followed by every element of b, followed by Append every element of W2 (row-major) preserving the exact order W1, b1, W2
                parts.append(layer.W1.ravel())
                parts.append(layer.b1.ravel())
                parts.append(layer.W2.ravel())
            else:
                raise TypeError(f"Unknown layer type: {type(layer)}")
        # Output Softmax weights go at the very end   
        parts.append(self.W_out.ravel())
        # Glue all 1D chunks end-to-end into shape (P,), then reshape to (P, 1).
        # np.concatenate always returns a fresh array (no aliasing to layer.W).
        return np.concatenate(parts).reshape(-1, 1)

    def unpack_params(self, theta: np.ndarray) -> None:
        """
        Load a 1D parameter vector `theta` of shape `(P, 1)` back into all hidden
        layer matrices and `self.W_out` in-place.

        Args:
            theta (np.ndarray, shape (P, 1)): Flattened parameter vector produced
                by an optimizer step.
        """
        flat = theta.ravel()
        if flat.size != self.count_parameters():
            raise ValueError(f"Expected theta of size {self.count_parameters()}, got {flat.size}.")
        idx = 0
        for layer in self.layers:
            if isinstance(layer, DenseLayer):
                # Take the next W.size numbers and reshape back to (n_in, n_out)
                layer.W = flat[idx : idx + layer.W.size].reshape(layer.W.shape)
                idx += layer.W.size
                # Take the next b.size numbers and reshape back to (n_out, 1)
                layer.b = flat[idx : idx + layer.b.size].reshape(layer.b.shape)
                idx += layer.b.size
            elif isinstance(layer, ResidualBlock):
                layer.W1 = flat[idx : idx + layer.W1.size].reshape(layer.W1.shape)
                idx += layer.W1.size
                layer.b1 = flat[idx : idx + layer.b1.size].reshape(layer.b1.shape)
                idx += layer.b1.size
                layer.W2 = flat[idx : idx + layer.W2.size].reshape(layer.W2.shape)
                idx += layer.W2.size

        self.W_out = flat[idx : idx + self.W_out.size].reshape(self.W_out.shape)

    def forward_hidden(self, X: np.ndarray) -> np.ndarray:
        """
        Propagate raw inputs `X` through all hidden layers up to the final
        hidden feature representation `H_last`.

        Args:
            X (np.ndarray, shape (d_in, m)): Raw input matrix (without bias row).

        Returns:
            H_last (np.ndarray, shape (hidden_dim, m)): Final hidden representation.
        """
        H = X #(d_in, m)
        for layer in self.layers:
            H = layer.forward(X)#(hidden_dim, m)
        return H

    def loss_and_grad(self, X: np.ndarray, C: np.ndarray, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Evaluate Softmax cross-entropy loss and full backpropagated gradient
        vector `grad_theta` for a mini-batch `(X, C)` at parameters `theta`.

        Signature matches Part 1 `loss_fn(W, X, C)` expected by `sgd` and `rmsprop`.

        Args:
            theta (np.ndarray, shape (P, 1)): Current flattened network parameters.
            X (np.ndarray, shape (d_in, m)): Mini-batch input matrix.
            C (np.ndarray, shape (n_classes, m)): One-hot target label matrix.

        Returns:
            loss (float): Average Softmax cross-entropy loss over the `m` samples.
            grad_theta (np.ndarray, shape (P, 1)): Flattened gradient dF / d(theta).
        """
        # 1. self.unpack_params(theta)
        # 2. H_last = self.forward_hidden(X)
        # 3. H_tilde = add_bias(H_last)
        # 4. loss, grad_W_out = softmax_loss(self.W_out, H_tilde, C)
        # 5. Compute G_H_tilde = (1 / m) * (self.W_out @ (P - C)) and strip bias row:
        #    G_H = G_H_tilde[:-1, :]
        # 6. Backpropagate G_H in reverse through self.layers, collecting layer grads
        # 7. Concatenate all parameter gradients into `grad_theta` of shape (P, 1)
        
        self.unpack_params(theta)
        H_last = self.forward_hidden(X)
        H_tilde = add_bias(H_last)
        loss, grad_W_out = softmax_loss(H_tilde, C, self.W_out)
        m = X.shape[1]
        logits = self.W_out.T @ H_tilde                                    # (n_classes, m)
        logits_shifted = logits - np.max(logits, axis=0, keepdims=True)    # stabilize exp()
        exp_logits = np.exp(logits_shifted)
        probs = exp_logits / np.sum(exp_logits, axis=0, keepdims=True)     # (n_classes, m), cols sum to 1
        # Gradient w.r.t. H_tilde (hidden activations + bias row):
        #   (hidden_dim + 1, n_classes) @ (n_classes, m) -> (hidden_dim + 1, m)
        G_H_tilde = (1 / m) * (self.W_out @ (probs - C))

        # Drop the last row (bias constant 1 has no earlier layer to backprop into):
        #   (hidden_dim + 1, m) -> (hidden_dim, m)
        G_H = G_H_tilde[:-1, :]

        # Backpropagate and collect each layer's gradient dictionary
        layer_grads = []  # list[dict], len = 0 -> grows to L_hid (in reverse order)

        for layer in reversed(self.layers):  # visits index L_hid - 1 down to 0
            # G_H in:  (n_out, m) -> (hidden_dim, m) on every iteration
            # G_H out: (n_in, m)  -> (hidden_dim, m) for layers L_hid - 1 .. 1
            #                        (d_in, m) after layer 0 (dF/dX, unused afterward)
            # grads dict:
            #   - DenseLayer:    {"W": (n_in, n_out), "b": (n_out, 1)}
            #     (layer 0 has W: (d_in, hidden_dim), b: (hidden_dim, 1))
            #   - ResidualBlock: {"W1": (n_hid, n_hid), "b1": (n_hid, 1), "W2": (n_hid, n_hid)}
            G_H, grads = layer.backward(G_H)
            layer_grads.append(grads)  # len += 1; holds [g_{L_hid - 1}, ..., g_0]

        layer_grads.reverse()  # in-place flip: len stays L_hid, now [g_0, ..., g_{L_hid - 1}]
        # Flip only the layer order back to 0 -> L-2 (keys inside each dict stay intact)
        #becouse we calculate from the last layer to the first but we still want the 
        # the gardiants to be saved in the correct order
        layer_grads.reverse()# len = L_hid, now in forward order
        # Flatten gradients in the exact same order as pack_params()
        parts = []                          # list[np.ndarray] of 1D arrays, len = 0
        for layer, grads in zip(self.layers, layer_grads):
            if isinstance(layer, DenseLayer):
                parts.extend([
                    grads["W"].ravel(),                                 # (n_in * n_out,)
                    grads["b"].ravel(),                                 # (n_out,)
                ])                                                      # len(parts) += 2
            elif isinstance(layer, ResidualBlock):
                parts.extend([
                    grads["W1"].ravel(),                                # (n_hid * n_hid,)
                    grads["b1"].ravel(),                                # (n_hid,)
                    grads["W2"].ravel(),                                # (n_hid * n_hid,)
                ])                                                      # len(parts) += 3
            else:
                raise TypeError(f"Unknown layer type: {type(layer)}")
        # Output Softmax gradients go last, matching pack_params()
        parts.append(grad_W_out.ravel())      # ((hidden_dim + 1) * n_classes,), len(parts) += 1
        # Final len(parts) = 2*(#Dense) + 3*(#ResBlock) + 1; sum of lengths = P
        grad_theta = np.concatenate(parts).reshape(-1, 1)  # concatenate -> (P,), reshape -> (P, 1)
        return float(loss), grad_theta        # (float, shape (P, 1))

    def predict_accuracy(self, X: np.ndarray, C: np.ndarray, theta: np.ndarray) -> float:
        """
        Compute classification accuracy (%) using Part 1 `softmax_accuracy`.

        Signature matches Part 1 `acc_fn(W, X, C)` expected by `sgd` and `rmsprop`.

        Args:
            theta (np.ndarray, shape (P, 1)): Flattened network parameters.
            X (np.ndarray, shape (d_in, m)): Input feature matrix.
            C (np.ndarray, shape (n_classes, m)): One-hot target label matrix.

        Returns:
            float: Classification accuracy in percent [0.0, 100.0].
        """
        
        self.unpack_params(theta)
        H_tilde = add_bias(self.forward_hidden(X))
        return softmax_accuracy(H_tilde, C, self.W_out)
