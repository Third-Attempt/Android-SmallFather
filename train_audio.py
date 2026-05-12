import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.utils.class_weight import compute_class_weight
import json

from models import AudioCNN
from utils import (
    FEATURES_DIR, MODELS_DIR, FIGURES_DIR, NUM_CLASSES,
    plot_training_curves
)

BS = 32
LR = 1e-3
MAX_EPOCHS = 50
PATIENCE = 10

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")


def load_spectrograms():
    data = {}
    for split in ['train', 'val', 'test']:
        X = np.load(FEATURES_DIR / f'mel_{split}_X.npy')
        y = np.load(FEATURES_DIR / f'mel_{split}_y.npy')
        X = X[:, np.newaxis, :, :]  # add channel dim for CNN
        data[split] = {
            'X': torch.FloatTensor(X),
            'y': torch.LongTensor(y)
        }
        print(f"  {split}: X={X.shape}")
    return data


def train_one_epoch(model, loader, criterion, optim):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optim.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optim.step()
        
        total_loss += loss.item() * len(yb)
        correct += (out.argmax(1) == yb).sum().item()
        total += len(yb)
    
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        out = model(xb)
        loss = criterion(out, yb)
        total_loss += loss.item() * len(yb)
        correct += (out.argmax(1) == yb).sum().item()
        total += len(yb)
    return total_loss / total, correct / total


@torch.no_grad()
def extract_features(model, X_tensor):
    model.eval()
    loader = DataLoader(TensorDataset(X_tensor), batch_size=BS)
    feats = []
    for (batch,) in loader:
        f = model.extract_features(batch.to(DEVICE))
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    print("=" * 50)
    print("Training Audio CNN")
    print("=" * 50)
    
    print("\nLoading spectrograms...")
    data = load_spectrograms()
    
    train_dl = DataLoader(
        TensorDataset(data['train']['X'], data['train']['y']),
        batch_size=BS, shuffle=True
    )
    val_dl = DataLoader(
        TensorDataset(data['val']['X'], data['val']['y']),
        batch_size=BS
    )
    
    # class weights so neutral doesnt get ignored (its underrepresented)
    cw = compute_class_weight('balanced', classes=np.arange(NUM_CLASSES),
                              y=data['train']['y'].numpy())
    weights = torch.FloatTensor(cw).to(DEVICE)
    
    model = AudioCNN(n_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    # halve lr if val loss plateaus for 5 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode='min', patience=5, factor=0.5
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nParams: {n_params:,}")
    
    # training
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = float('inf')
    wait = 0
    
    print(f"\nTraining (max {MAX_EPOCHS} epochs, patience={PATIENCE})...\n")
    
    for ep in range(MAX_EPOCHS):
        t_loss, t_acc = train_one_epoch(model, train_dl, criterion, optim)
        v_loss, v_acc = evaluate(model, val_dl, criterion)
        scheduler.step(v_loss)
        
        history['train_loss'].append(t_loss)
        history['val_loss'].append(v_loss)
        history['train_acc'].append(t_acc)
        history['val_acc'].append(v_acc)
        
        print(f"Epoch {ep+1:3d}/{MAX_EPOCHS} | "
              f"Train: {t_loss:.4f} / {t_acc:.3f} | Val: {v_loss:.4f} / {v_acc:.3f}")
        
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            wait = 0
            torch.save(model.state_dict(), MODELS_DIR / 'audio_cnn.pth')
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"\nEarly stopping at epoch {ep+1}")
                break
    
    plot_training_curves(history, 'Audio CNN',
                        save_path=FIGURES_DIR / 'audio_training_curves.png')
    
    # test
    model.load_state_dict(torch.load(MODELS_DIR / 'audio_cnn.pth', weights_only=True))
    test_dl = DataLoader(
        TensorDataset(data['test']['X'], data['test']['y']), batch_size=BS
    )
    test_loss, test_acc = evaluate(model, test_dl, criterion)
    print(f"\nTest Accuracy: {test_acc:.3f}")
    
    # extract features for fusion
    print("\nExtracting features for fusion...")
    for split in ['train', 'val', 'test']:
        f = extract_features(model, data[split]['X'])
        np.save(FEATURES_DIR / f'audio_feat_{split}.npy', f)
        print(f"  {split}: {f.shape}")
    
    # save predictions for late fusion
    model.eval()
    results = {}
    for split in ['train', 'val', 'test']:
        loader = DataLoader(TensorDataset(data[split]['X']), batch_size=BS)
        all_probs = []
        for (batch,) in loader:
            logits = model(batch.to(DEVICE))
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().detach().numpy())
        probs_arr = np.concatenate(all_probs, axis=0)
        np.save(FEATURES_DIR / f'audio_probs_{split}.npy', probs_arr)
        
        preds = probs_arr.argmax(axis=1)
        acc = (preds == data[split]['y'].numpy()).mean()
        results[split] = float(acc)
    
    with open(MODELS_DIR / 'audio_results.json', 'w') as f:
        json.dump({
            'test_accuracy': test_acc,
            'split_accuracies': results,
            'best_val_loss': best_val_loss,
            'epochs_trained': len(history['train_loss']),
            'history': history
        }, f, indent=2)
    
    print("\nAudio CNN done! Next: python train_text.py")


if __name__ == '__main__':
    main()
