from SoftMax import softmax_loss
from data_utils import load_data
from sgd import sgd
import numpy as np
import matplotlib.pyplot as plt

def accuracy(X, C, W):
    """""
    X: n x m
    C: l x m
    W: n x l
    """""
    results = X.T @ W  # m x l
    prediction = np.argmax(results, axis=1) # m
    true = np.argmax(C, axis=0) # m
    return np.mean(prediction == true)


np.random.seed(0) 
Yt, Ct, Yv, Cv = load_data("PeaksData.mat")
Xt = np.vstack([Yt, np.ones((1, Yt.shape[1]))])              # X → Xt
Xv = np.vstack([Yv, np.ones((1, Yv.shape[1]))])              # חדש: bias לוולידציה
n = Xt.shape[0]                                              # X → Xt
l = Ct.shape[0]


#-------training------------------
W0 = np.random.randn(n, l)
W, batch_losses, epoch_losses, W_history = sgd(softmax_loss, Xt, Ct, W0, lr=0.01, batch_size=10, num_epochs=200)




#-------subsampling for measurements------------------
idx_t = np.random.permutation(Xt.shape[1])[:2000]                     # 2000 random indices for training
idx_v = np.random.permutation(Xv.shape[1])[:2000]                # 2000 random indices for validation
Xt_sub, Ct_sub = Xt[:, idx_t], Ct[:, idx_t]
Xv_sub, Cv_sub = Xv[:, idx_v], Cv[:, idx_v]



#-------measurements------------------
train_acc = [accuracy(Xt_sub, Ct_sub, Wk) for Wk in W_history]
val_acc = [accuracy(Xv_sub, Cv_sub, Wk) for Wk in W_history]
train_loss = [softmax_loss(Xt_sub, Ct_sub, Wk)[0] for Wk in W_history]
val_loss = [softmax_loss(Xv_sub, Cv_sub, Wk)[0] for Wk in W_history]




#-------plotting------------------
epochs = range(len(train_acc))       
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Graph 1: accuracy
axes[0].plot(epochs, np.array(train_acc) * 100, label='train')
axes[0].plot(epochs, np.array(val_acc) * 100, label='validation')
axes[0].set_ylabel('accuracy (%)')
axes[0].set_xlabel('epoch')
axes[0].legend()
axes[0].set_title('Training and Validation Accuracy')
axes[0].grid(True,alpha=0.3)

# Graph 2: loss
axes[1].plot(epochs, train_loss, label='train')
axes[1].plot(epochs, val_loss, label='validation')
axes[1].set_ylabel('loss')
axes[1].set_xlabel('epoch')
axes[1].legend()
axes[1].set_title('Training and Validation Loss')
axes[1].grid(True,alpha=0.3)


plt.tight_layout()
plt.savefig('softmax_sgd_results.png', dpi=150)
plt.show()


#-------diagnostics------------------
# 1. האם W הסופי במינימום? נורמת הגרדיאנט על כל הטריין
loss_W0,  grad_W0  = softmax_loss(Xt, Ct, W0)
loss_end, grad_end = softmax_loss(Xt, Ct, W)
print("full-data loss  at W0   :", loss_W0)
print("full-data loss  at final:", loss_end)
print("||grad|| at W0          :", np.linalg.norm(grad_W0))
print("||grad|| at final W     :", np.linalg.norm(grad_end))
print("ratio (W0 / final)      :", np.linalg.norm(grad_W0) / np.linalg.norm(grad_end))

# 2. האם ה-loss מחושב נכון? ב-W=0 חייב לצאת ln(l)
loss_zero = softmax_loss(Xt, Ct, np.zeros((n, l)))[0]
print("loss at W=0             :", loss_zero, "  expected:", np.log(l))

# 3. התפלגות המחלקות: מה הייתה נותנת "תמיד לנחש את הנפוצה"
props = Ct.mean(axis=1)
print("class proportions       :", np.round(props, 3))
print("majority-class baseline :", props.max())