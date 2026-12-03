import numpy as np
import matplotlib.pyplot as plt
from Grad_test import gradient_test
from sgd import sgd


#------Creating least squares problem----------------
np.random.seed(0)
n=5
m=1000

X = np.random.randn(n, m)
w_true = np.random.randn(n, 1)
noise = 0.01 * np.random.randn(1, m)  ###----לשאול את שוהם מה דעתו
y = w_true.T @ X +noise

w_star = np.linalg.lstsq(X.T, y.T, rcond=None)[0]

#--loss function and gradient for least squares
def ls_loss(X, y, w):
    """
    X: n x m
    y: 1 x m
    w: n x 1
    """
    m = X.shape[1]
    residuals = y - w.T @ X
    loss = (1 / (2 * m)) * np.sum(residuals ** 2)
    grad = -(1 / m) * X @ residuals.T
    return loss, grad

#------Gradient test----------------
w_rand = np.random.randn(n, 1)
zero, first = gradient_test(ls_loss, X, y, w_rand)
print("Gradient test (expect ~2, ~4):")
for i in range(len(zero) - 1):
    print(f"{zero[i] / zero[i+1]:.3f}   {first[i] / first[i+1]:.3f}")




# ------------SGD Demo-----------------
w0 = np.zeros((n, 1))
W, batch_losses, epoch_losses, W_history = sgd(ls_loss, X, y, w0,
                                    lr=0.1, batch_size=32, num_epochs=50)

print("||W - w_star|| =", np.linalg.norm(W - w_star))
print("final loss     =", epoch_losses[-1])
print("optimal loss   =", ls_loss(X, y, w_star)[0])
dists = [np.linalg.norm(Wk - w_star) for Wk in W_history]



# ----------------plotting-------------------------
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

axes[0].semilogy(range(1, len(epoch_losses) + 1), epoch_losses, 'o-')
axes[0].set_xlabel('epoch')
axes[0].set_ylabel('loss (mean over batches)')
axes[0].set_title('SGD on LS — loss per epoch')
axes[0].grid(True, which='both', alpha=0.3)

axes[1].semilogy(batch_losses, linewidth=0.7)
axes[1].set_xlabel('iteration (batch)')
axes[1].set_ylabel('batch loss')
axes[1].set_title('SGD on LS — loss per batch (noisy)')
axes[1].grid(True, which='both', alpha=0.3)

axes[2].semilogy(range(len(dists)), dists, 'o-')
axes[2].set_xlabel('epoch')
axes[2].set_ylabel('||W_k - w*||')
axes[2].set_title('SGD on LS — distance from optimum')
axes[2].grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.savefig("sgd_ls_demo.png", dpi=150)
plt.show()