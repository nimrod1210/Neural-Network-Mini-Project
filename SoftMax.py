import numpy as np
from data_utils import load_data


def add_bias(Y: np.ndarray) -> np.ndarray:
    """
    Append a row of ones to Y of shape (d, m) -> (d + 1, m) to absorb bias into W
    """
    return np.vstack([Y,np.ones((1,Y.shape[1]),dtype=Y.dtype)])


def softmax_loss(X, C, W):
    """
     Compute the softmax cross-entropy loss and its gradient.
    The loss is:        
            F(W) = -(1/m) * sum_{i=1}^{m} sum_{k=1}^{l} c_{ik} * log(P_{ik}),
    where:
            P_{ik} = exp(x_i^T w_k) / sum_{j=1}^{l} exp(x_i^T w_j).

    Numerical stability:
      - Each row of Z = X^T W is subtracted by its max before exponentiating,
        which prevents overflow in exp.
      - log(P) is computed as Z - log(sum(exp(Z))) instead of np.log(P).
        This avoids log(0) = -inf when a probability underflows to 0,
        which would otherwise produce 0 * (-inf) = nan in the loss.

    Parameters
    ----------
    X : ndarray of shape (n, m)
        Data matrix; each column is a sample with n features.
    C : ndarray of shape (l, m)
        One-hot indicator matrix; C[k, i] = 1 iff sample i belongs to class k.
    W : ndarray of shape (n, l)
        Weight matrix; column k holds the weights w_k of class k.

    Returns
    -------
    loss : float
        The average cross-entropy loss F(W).
    grad : ndarray of shape (n, l)
        The gradient of F with respect to W:
            grad = (1/m) * X @ (P - C^T).
    """
    m = X.shape[1]      # num of samples
    Z = X.T @ W        # (m, n) @ (n, l) = (m, l) - Z_ik = score of class k for sample i
    Z = Z - np.max(Z, axis=1, keepdims=True)  # AVOID OVERFLOW-subtract from each row the max
    exp_Z = np.exp(Z)
    exp_Z_sum = np.sum(exp_Z, axis=1, keepdims=True)
    softmax = exp_Z / exp_Z_sum
    log_softmax = Z - np.log(exp_Z_sum) ## AVOID UNDERFLOW
    ## Z-log(exp_Z_sum) = log(exp_Z) - log(exp_Z_sum) =log(exp_Z/exp_Z_sum)
    ## log(1) = 0 --> not increasing the error , log(0) = -inf --> increasing the error. safe calcluation to avoid underflow 
    loss = (-1/m) * np.sum(C.T * np.log(softmax))
    grad = X @ (softmax - C.T) / m      ## gradient w.r.t the weights
    return loss, grad

def softmax_accuracy(X: np.ndarray, C: np.ndarray, W: np.ndarray) -> float:
    """success is defined by any percentage if success"""
    scores = X.T @ W
    preds = np.argmax(scores, axis=1)
    labels = np.argmax(C, axis=0)
    return float(np.mean(preds == labels) * 100.0)

if __name__ == "__main__":
    Yt, Ct, Yv, Cv = load_data("PeaksData.mat")
    X = np.vstack([Yt, np.ones((1, Yt.shape[1]))])   # adding bias term
    n = X.shape[0]
    l = Ct.shape[0]
    print("Zero weights loss:",softmax_loss(X, Ct, np.zeros((n, l))))
    print("Random weights loss:",softmax_loss(X, Ct, np.random.randn(n, l)))
