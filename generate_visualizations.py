"""
Generate visualizations for the report.
Direction 1: Optimization (SGD vs MomentGD on CNN)
Direction 2: Regularization (CNN with vs without L2 weight decay)
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import os
import gzip
from struct import unpack

import mynn as nn

FIGS_DIR = './figs'
os.makedirs(FIGS_DIR, exist_ok=True)

plt.rcParams.update({
    'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12,
    'legend.fontsize': 11, 'figure.dpi': 150, 'savefig.bbox': 'tight',
})

with open('./results/all_results.pickle', 'rb') as f:
    results = pickle.load(f)

colors = {
    'mlp': '#E74C3C', 'cnn': '#3498DB', 'cnn_sgd': '#F39C12',
    'cnn_no_wd': '#9B59B6', 'cnn_l2': '#2ECC71'
}

# ============================================================
# Figure 1: Training curves — all models
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
labels = {
    'mlp': 'MLP', 'cnn': 'CNN (MomGD)', 'cnn_sgd': 'CNN (SGD)',
    'cnn_no_wd': 'CNN (No L2)', 'cnn_l2': 'CNN (L2)'
}
for name in ['mlp', 'cnn', 'cnn_sgd', 'cnn_l2']:
    if name not in results: continue
    r = results[name]
    axes[0].plot(r['tl'], color=colors[name], label=labels[name], linewidth=1.5)
    axes[1].plot(r['vl'], color=colors[name], label=labels[name], linewidth=1.5)
axes[0].set_title('Training Loss'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].set_title('Validation Loss'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
axes[1].legend(); axes[1].grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'loss_curves.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'loss_curves.png'))
plt.close()

# Accuracy curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name in ['mlp', 'cnn', 'cnn_sgd', 'cnn_l2']:
    if name not in results: continue
    r = results[name]
    axes[0].plot(r['ta'], color=colors[name], label=labels[name], linewidth=1.5)
    axes[1].plot(r['va'], color=colors[name], label=labels[name], linewidth=1.5)
axes[0].set_title('Training Accuracy'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].set_title('Validation Accuracy'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
axes[1].legend(); axes[1].grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'accuracy_curves.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'accuracy_curves.png'))
plt.close()

# ============================================================
# Figure 2: Test Accuracy Bar Chart
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
names = ['mlp', 'cnn', 'cnn_sgd', 'cnn_l2']
display_names = ['MLP\nBaseline', 'CNN\n(MomGD)', 'CNN\n(SGD)', 'CNN\n(L2 Reg)']
test_accs = [results[n]['test_acc'] * 100 for n in names]
bar_colors = [colors[n] for n in names]
bars = ax.bar(display_names, test_accs, color=bar_colors, edgecolor='black', linewidth=0.5)
for bar, acc in zip(bars, test_accs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{acc:.2f}%',
            ha='center', va='bottom', fontweight='bold', fontsize=12)
ax.set_ylabel('Test Accuracy (%)'); ax.set_title('Test Accuracy Comparison')
ax.set_ylim(0, max(test_accs) + 4); ax.grid(True, alpha=0.2, axis='y')
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'test_accuracy_bar.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'test_accuracy_bar.png'))
plt.close()

# ============================================================
# Figure 3: MLP Weight Visualization
# ============================================================
fig, axes = plt.subplots(4, 5, figsize=(10, 8))
mlp_model = nn.models.Model_MLP()
mlp_model.load_model('./best_models/mlp_best.pickle')
W1 = mlp_model.layers[0].params['W']
np.random.seed(42)
indices = np.random.choice(600, 20, replace=False)
for idx, ax in enumerate(axes.flat):
    ax.matshow(W1.T[idx].reshape(28, 28), cmap='RdBu_r')
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle('MLP: 20 First-Layer Weight Visualizations', fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'mlp_weights.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'mlp_weights.png'))
plt.close()

# ============================================================
# Figure 4: CNN Conv Filter Visualization
# ============================================================
cnn_model = nn.models.Model_CNN()
cnn_model.load_model('./best_models/cnn_best.pickle')
conv_W = cnn_model.layers[0].params['W']
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for i, ax in enumerate(axes.flat):
    ax.matshow(conv_W[i, 0], cmap='RdBu_r')
    ax.set_title(f'Filter {i + 1}', fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle('CNN: 8 Learned Convolution Filters', fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'cnn_filters.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'cnn_filters.png'))
plt.close()

# ============================================================
# Figure 5: Feature Maps
# ============================================================
test_images_path = './dataset/MNIST/t10k-images-idx3-ubyte.gz'
test_labels_path = './dataset/MNIST/t10k-labels-idx1-ubyte.gz'
with gzip.open(test_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)
with gzip.open(test_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    test_labs = np.frombuffer(f.read(), dtype=np.uint8)

test_imgs_norm = test_imgs.astype(np.float32) / 255.0
sample = test_imgs_norm[:1]
h = sample.reshape(1, 1, 28, 28)
conv_layer = cnn_model.seq_layers[0]
conv_out = conv_layer(h)
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(conv_out[0, i], cmap='viridis')
    ax.set_title(f'Channel {i + 1}', fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle('CNN Feature Maps After First Conv Layer', fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'feature_maps.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'feature_maps.png'))
plt.close()

# ============================================================
# Figure 6: Misclassified Samples
# ============================================================
cnn_logits = cnn_model(test_imgs_norm)
cnn_preds = np.argmax(cnn_logits, axis=1)
mis_idx = np.where(cnn_preds != test_labs)[0]

fig, axes = plt.subplots(3, 6, figsize=(14, 7))
np.random.seed(42)
selected = np.random.choice(mis_idx, min(18, len(mis_idx)), replace=False)
for i, ax in enumerate(axes.flat):
    ax.imshow(test_imgs[selected[i]].reshape(28, 28), cmap='gray')
    ax.set_title(f'True: {test_labs[selected[i]]}, Pred: {cnn_preds[selected[i]]}', fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle('Misclassified Samples (CNN Model)', fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'misclassified.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'misclassified.png'))
plt.close()

# ============================================================
# Figure 7: Confusion Matrix
# ============================================================
confusion = np.zeros((10, 10), dtype=int)
for true_l, pred_l in zip(test_labs, cnn_preds):
    confusion[true_l, pred_l] += 1
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.matshow(confusion, cmap='Blues')
for i in range(10):
    for j in range(10):
        ax.text(j, i, confusion[i, j], ha='center', va='center', fontsize=10,
                color='white' if confusion[i, j] > confusion.max() / 2 else 'black')
ax.set_xlabel('Predicted Label'); ax.set_ylabel('True Label')
ax.set_title('Confusion Matrix (CNN Model)')
ax.set_xticks(range(10)); ax.set_yticks(range(10))
fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(os.path.join(FIGS_DIR, 'confusion_matrix.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'confusion_matrix.png'))
plt.close()

# ============================================================
# Figure 8: Direction 1 — Optimizer Comparison (val acc)
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5))
for name, lbl in [('cnn', 'CNN (MomentGD, lr=0.005)'), ('cnn_sgd', 'CNN (SGD, lr=0.01)')]:
    r = results[name]
    ax.plot(r['va'], color=colors[name], label=f"{lbl} → Test: {r['test_acc']*100:.2f}%",
            linewidth=2, marker='o', markersize=4)
ax.set_xlabel('Epoch'); ax.set_ylabel('Validation Accuracy')
ax.set_title('Direction 1: Optimizer Comparison — Momentum GD vs SGD')
ax.legend(); ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'optimizer_comparison.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'optimizer_comparison.png'))
plt.close()

# ============================================================
# Figure 9: Direction 2 — Regularization Comparison (val acc)
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5))
for name, lbl in [('cnn_no_wd', 'CNN (No L2)'), ('cnn_l2', 'CNN (L2 λ=1e-4)')]:
    r = results[name]
    ax.plot(r['va'], color=colors[name], label=f"{lbl} → Test: {r['test_acc']*100:.2f}%",
            linewidth=2, marker='o', markersize=4)
ax.set_xlabel('Epoch'); ax.set_ylabel('Validation Accuracy')
ax.set_title('Direction 2: Regularization — With vs Without L2 Weight Decay')
ax.legend(); ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'regularization_comparison.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'regularization_comparison.png'))
plt.close()

# ============================================================
# Figure 10: Weight distribution comparison (L2 vs No L2)
# ============================================================
cnn_l2_model = nn.models.Model_CNN()
cnn_l2_model.load_model('./best_models/cnn_l2.pickle')
cnn_no_wd_model = nn.models.Model_CNN()
cnn_no_wd_model.load_model('./best_models/cnn_no_wd.pickle')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(cnn_no_wd_model.layers[1].params['W'].flatten(), bins=50, alpha=0.7, color=colors['cnn_no_wd'])
axes[0].set_title('Weight Distribution (No L2)')
axes[0].set_xlabel('Weight value'); axes[0].set_ylabel('Frequency')
axes[1].hist(cnn_l2_model.layers[1].params['W'].flatten(), bins=50, alpha=0.7, color=colors['cnn_l2'])
axes[1].set_title('Weight Distribution (With L2, λ=1e-4)')
axes[1].set_xlabel('Weight value'); axes[1].set_ylabel('Frequency')
fig.suptitle('Linear Layer Weight Distributions: L2 Regularization Effect', fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, 'weight_distribution.pdf'))
fig.savefig(os.path.join(FIGS_DIR, 'weight_distribution.png'))
plt.close()

print('All visualizations saved to ./figs/')
print('Done!')
