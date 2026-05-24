"""
Master experiment script for Project 1.
Trains MLP baseline, CNN, and runs:
  Direction 1: Optimization (SGD vs Momentum GD)
  Direction 2: Regularization (with vs without L2 / weight decay)
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import pickle
import sys
import shutil

sys.path.insert(0, os.path.dirname(__file__))
import mynn as nn
from mynn.runner_v2 import RunnerV2, load_mnist_data

np.random.seed(309)
os.makedirs('./results', exist_ok=True)
os.makedirs('./best_models', exist_ok=True)

(train_imgs, train_labs), (val_imgs, val_labs), (test_imgs, test_labs) = load_mnist_data()
print(f'Train: {train_imgs.shape}, Val: {val_imgs.shape}, Test: {test_imgs.shape}')

# Per-epoch milestones (each epoch = 50000/32 ≈ 1562 batches)
BATCHES_PER_EPOCH = 50000 // 32
N_EPOCHS = 10

results = {}

# ============================================================
# Experiment 1: MLP Baseline
# ============================================================
print('\n' + '=' * 60)
print('Experiment 1: MLP Baseline [784, 600, 10]')
print('=' * 60)

mlp_model = nn.models.Model_MLP([784, 600, 10], 'ReLU', [1e-4, 1e-4])
mlp_optim = nn.optimizer.SGD(init_lr=0.06, model=mlp_model)
mlp_sched = nn.lr_scheduler.MultiStepLR(optimizer=mlp_optim, milestones=[3*BATCHES_PER_EPOCH, 6*BATCHES_PER_EPOCH], gamma=0.5)
mlp_loss = nn.op.MultiCrossEntropyLoss(model=mlp_model, max_classes=10)
mlp_runner = RunnerV2(mlp_model, mlp_optim, nn.metric.accuracy, mlp_loss, batch_size=32, scheduler=mlp_sched)
mlp_runner.train(train_imgs, train_labs, val_imgs, val_labs, num_epochs=N_EPOCHS, save_dir='./best_models', log_iters=0)

mlp_test_acc, mlp_test_loss = mlp_runner.evaluate(test_imgs, test_labs)
print(f'MLP Test Accuracy: {mlp_test_acc:.4f}, Test Loss: {mlp_test_loss:.4f}')

results['mlp'] = {
    'train_loss': mlp_runner.train_loss_history,
    'train_acc': mlp_runner.train_acc_history,
    'val_loss': mlp_runner.val_loss_history,
    'val_acc': mlp_runner.val_acc_history,
    'test_acc': mlp_test_acc,
    'test_loss': mlp_test_loss,
    'best_val_acc': mlp_runner.best_val_acc,
}
if mlp_runner.best_model_path:
    shutil.copy(mlp_runner.best_model_path, './best_models/mlp_best.pickle')

# ============================================================
# Experiment 2: CNN
# ============================================================
print('\n' + '=' * 60)
print('Experiment 2: CNN [Conv(1,8,k=3,p=1) + ReLU + Flatten + Linear(6272,10)]')
print('=' * 60)

cnn_config = [
    {'type': 'conv2D', 'in_channels': 1, 'out_channels': 8, 'kernel_size': 3, 'stride': 1, 'padding': 1},
    {'type': 'ReLU'},
    {'type': 'Flatten'},
    {'type': 'Linear', 'in_dim': 8 * 28 * 28, 'out_dim': 10},
]
cnn_model = nn.models.Model_CNN(cnn_config)
cnn_optim = nn.optimizer.MomentGD(init_lr=0.005, model=cnn_model, mu=0.9)
cnn_sched = nn.lr_scheduler.MultiStepLR(optimizer=cnn_optim, milestones=[4*BATCHES_PER_EPOCH, 7*BATCHES_PER_EPOCH], gamma=0.5)
cnn_loss = nn.op.MultiCrossEntropyLoss(model=cnn_model, max_classes=10)
cnn_runner = RunnerV2(cnn_model, cnn_optim, nn.metric.accuracy, cnn_loss, batch_size=32, scheduler=cnn_sched)
cnn_runner.train(train_imgs, train_labs, val_imgs, val_labs, num_epochs=N_EPOCHS, save_dir='./best_models', log_iters=0)

cnn_test_acc, cnn_test_loss = cnn_runner.evaluate(test_imgs, test_labs)
print(f'CNN Test Accuracy: {cnn_test_acc:.4f}, Test Loss: {cnn_test_loss:.4f}')

results['cnn'] = {
    'train_loss': cnn_runner.train_loss_history,
    'train_acc': cnn_runner.train_acc_history,
    'val_loss': cnn_runner.val_loss_history,
    'val_acc': cnn_runner.val_acc_history,
    'test_acc': cnn_test_acc,
    'test_loss': cnn_test_loss,
    'best_val_acc': cnn_runner.best_val_acc,
}
if cnn_runner.best_model_path:
    shutil.copy(cnn_runner.best_model_path, './best_models/cnn_best.pickle')

# ============================================================
# Experiment 3: Regularization (Direction 2) — CNN without weight decay
# ============================================================
print('\n' + '=' * 60)
print('Experiment 3: CNN without Weight Decay [Regularization comparison]')
print('=' * 60)

deep_cnn_config = [
    {'type': 'conv2D', 'in_channels': 1, 'out_channels': 8, 'kernel_size': 3, 'stride': 1, 'padding': 1},
    {'type': 'ReLU'},
    {'type': 'conv2D', 'in_channels': 8, 'out_channels': 16, 'kernel_size': 3, 'stride': 2, 'padding': 1},
    {'type': 'ReLU'},
    {'type': 'Flatten'},
    {'type': 'Linear', 'in_dim': 16 * 14 * 14, 'out_dim': 10},
]
deep_cnn_model = nn.models.Model_CNN(deep_cnn_config)
deep_cnn_optim = nn.optimizer.MomentGD(init_lr=0.005, model=deep_cnn_model, mu=0.9)
deep_cnn_sched = nn.lr_scheduler.MultiStepLR(optimizer=deep_cnn_optim, milestones=[4*BATCHES_PER_EPOCH, 7*BATCHES_PER_EPOCH], gamma=0.5)
deep_cnn_loss = nn.op.MultiCrossEntropyLoss(model=deep_cnn_model, max_classes=10)
deep_cnn_runner = RunnerV2(deep_cnn_model, deep_cnn_optim, nn.metric.accuracy, deep_cnn_loss, batch_size=32, scheduler=deep_cnn_sched)
deep_cnn_runner.train(train_imgs, train_labs, val_imgs, val_labs, num_epochs=N_EPOCHS, save_dir='./best_models', log_iters=0)

deep_test_acc, deep_test_loss = deep_cnn_runner.evaluate(test_imgs, test_labs)
print(f'Deep CNN Test Accuracy: {deep_test_acc:.4f}, Test Loss: {deep_test_loss:.4f}')

results['deep_cnn'] = {
    'train_loss': deep_cnn_runner.train_loss_history,
    'train_acc': deep_cnn_runner.train_acc_history,
    'val_loss': deep_cnn_runner.val_loss_history,
    'val_acc': deep_cnn_runner.val_acc_history,
    'test_acc': deep_test_acc,
    'test_loss': deep_test_loss,
    'best_val_acc': deep_cnn_runner.best_val_acc,
}
if deep_cnn_runner.best_model_path:
    shutil.copy(deep_cnn_runner.best_model_path, './best_models/deep_cnn_best.pickle')

# ============================================================
# Experiment 4: Optimization (Direction 1) — CNN w/ SGD
# ============================================================
print('\n' + '=' * 60)
print('Experiment 4: CNN w/ SGD [Optimization: SGD vs Momentum GD]')
print('=' * 60)

cnn_sgd_model = nn.models.Model_CNN(cnn_config)
cnn_sgd_optim = nn.optimizer.SGD(init_lr=0.01, model=cnn_sgd_model)
cnn_sgd_sched = nn.lr_scheduler.MultiStepLR(optimizer=cnn_sgd_optim, milestones=[4*BATCHES_PER_EPOCH, 7*BATCHES_PER_EPOCH], gamma=0.5)
cnn_sgd_loss = nn.op.MultiCrossEntropyLoss(model=cnn_sgd_model, max_classes=10)
cnn_sgd_runner = RunnerV2(cnn_sgd_model, cnn_sgd_optim, nn.metric.accuracy, cnn_sgd_loss, batch_size=32, scheduler=cnn_sgd_sched)
cnn_sgd_runner.train(train_imgs, train_labs, val_imgs, val_labs, num_epochs=N_EPOCHS, save_dir='./best_models', log_iters=0)

sgd_test_acc, sgd_test_loss = cnn_sgd_runner.evaluate(test_imgs, test_labs)
print(f'CNN-SGD Test Accuracy: {sgd_test_acc:.4f}, Test Loss: {sgd_test_loss:.4f}')

results['cnn_sgd'] = {
    'train_loss': cnn_sgd_runner.train_loss_history,
    'train_acc': cnn_sgd_runner.train_acc_history,
    'val_loss': cnn_sgd_runner.val_loss_history,
    'val_acc': cnn_sgd_runner.val_acc_history,
    'test_acc': sgd_test_acc,
    'test_loss': sgd_test_loss,
    'best_val_acc': cnn_sgd_runner.best_val_acc,
}
if cnn_sgd_runner.best_model_path:
    shutil.copy(cnn_sgd_runner.best_model_path, './best_models/cnn_sgd_best.pickle')

# Save all results
with open('./results/all_results.pickle', 'wb') as f:
    pickle.dump(results, f)

print('\n' + '=' * 60)
print('All experiments complete!')
print('=' * 60)

print('\n' + '-' * 70)
print(f'{"Model":<30} {"Best Val Acc":>12} {"Test Acc":>12} {"Test Loss":>12}')
print('-' * 70)
for name, r in results.items():
    print(f'{name:<30} {r["best_val_acc"]:>12.4f} {r["test_acc"]:>12.4f} {r["test_loss"]:>12.4f}')
print('-' * 70)
