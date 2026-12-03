import numpy as np

def softmax_loss(X, C, W):
    m = X.shape[1]
    Z = X.T @ W        # (m, n) @ (n, l) = (m, l)
    Z = Z - np.max(Z, axis=1, keepdims=True)  # DeppLearning.pdf - 1.2 - Remark 2 - Computing extreme exponentials “safely”
    ez = np.exp(Z)
    s=np.sum(ez, axis=1, keepdims=True)
    P = ez / s      # softmax
    log_P = Z - np.log(s) # softmax log
    loss = -np.sum(C.T * log_P) / m        # safe log
    grad = X @ (P - C.T) / m                              # softmax gradient
    return loss, grad

def accuracy(X, C, W):
    # X: (n+1) × m,  C: l × m (one-hot),  W: (n+1) × l
    # מחזירה את אחוז הדגימות שסווגו נכון
    m = X.shape[1]
    Z = X.T @ W
    Z = Z - np.max(Z, axis=1, keepdims=True)
    ez = np.exp(Z)
    s = np.sum(ez, axis=1, keepdims=True)
    P = ez / s
    y_pred = np.argmax(P, axis=1)
    y_true = np.argmax(C, axis=0)
    return np.mean(y_pred == y_true)