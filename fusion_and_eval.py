import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, accuracy_score
import json
import matplotlib.pyplot as plt

from models import EarlyFusionNet
from utils import (
    FEATURES_DIR, MODELS_DIR, FIGURES_DIR, NUM_CLASSES,
    EMOTION_LIST, plot_training_curves, plot_confusion_matrix
)

BS = 32
LR = 1e-3
MAX_EPOCHS = 50
PATIENCE = 10
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_features():
    data = {}
    for split in ['train', 'val', 'test']:
        data[split] = {
            'audio_feat': np.load(FEATURES_DIR / f'audio_feat_{split}.npy'),
            'text_feat': np.load(FEATURES_DIR / f'text_feat_{split}.npy'),
            'audio_probs': np.load(FEATURES_DIR / f'audio_probs_{split}.npy'),
            'text_probs': np.load(FEATURES_DIR / f'text_probs_{split}.npy'),
            'y': np.load(FEATURES_DIR / f'mel_{split}_y.npy'),
        }
    return data


def train_early_fusion(data):
    print("\n-- Early Fusion --")
    
    # concat audio + text features into one big vector
    train_X = torch.FloatTensor(np.concatenate([
        data['train']['audio_feat'], data['train']['text_feat']
    ], axis=1))
    train_y = torch.LongTensor(data['train']['y'])
    
    val_X = torch.FloatTensor(np.concatenate([
        data['val']['audio_feat'], data['val']['text_feat']
    ], axis=1))
    val_y = torch.LongTensor(data['val']['y'])
    
    test_X = torch.FloatTensor(np.concatenate([
        data['test']['audio_feat'], data['test']['text_feat']
    ], axis=1))
    test_y = torch.LongTensor(data['test']['y'])
    
    train_dl = DataLoader(TensorDataset(train_X, train_y), batch_size=BS, shuffle=True)
    val_dl = DataLoader(TensorDataset(val_X, val_y), batch_size=BS)
    
    model = EarlyFusionNet(n_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, patience=5, factor=0.5)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = float('inf')
    wait = 0
    
    for ep in range(MAX_EPOCHS):
        # train
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            a_feat = xb[:, :128]
            t_feat = xb[:, 128:]
            optim.zero_grad()
            out = model(a_feat, t_feat)
            loss = criterion(out, yb)
            loss.backward()
            optim.step()
            t_loss += loss.item() * len(yb)
            t_correct += (out.argmax(1) == yb).sum().item()
            t_total += len(yb)
        
        # val
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb[:, :128], xb[:, 128:])
                loss = criterion(out, yb)
                v_loss += loss.item() * len(yb)
                v_correct += (out.argmax(1) == yb).sum().item()
                v_total += len(yb)
        
        tl = t_loss / t_total; vl = v_loss / v_total
        ta = t_correct / t_total; va = v_correct / v_total
        history['train_loss'].append(tl)
        history['val_loss'].append(vl)
        history['train_acc'].append(ta)
        history['val_acc'].append(va)
        scheduler.step(vl)
        
        if ep % 10 == 0:
            print(f"  Epoch {ep+1:3d} | Train: {ta:.3f} | Val: {va:.3f}")
        
        if vl < best_val_loss:
            best_val_loss = vl
            wait = 0
            torch.save(model.state_dict(), MODELS_DIR / 'early_fusion.pth')
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stopping at epoch {ep+1}")
                break
    
    plot_training_curves(history, 'Early Fusion',
                        save_path=FIGURES_DIR / 'fusion_training_curves.png')
    
    model.load_state_dict(torch.load(MODELS_DIR / 'early_fusion.pth', weights_only=True))
    model.eval()
    with torch.no_grad():
        test_dev = test_X.to(DEVICE)
        preds = model(test_dev[:, :128], test_dev[:, 128:]).argmax(1).cpu().numpy()
    
    acc = accuracy_score(data['test']['y'], preds)
    print(f"  Test Acc: {acc:.3f}")
    return preds, acc, history


def late_fusion(data):
    # combine probability outputs from both models
    print("\n-- Late Fusion --")
    
    audio_probs = data['test']['audio_probs']
    text_probs = data['test']['text_probs']
    y_true = data['test']['y']
    results = {}
    
    # average
    avg = (audio_probs + text_probs) / 2
    avg_preds = avg.argmax(axis=1)
    avg_acc = accuracy_score(y_true, avg_preds)
    results['average'] = {'preds': avg_preds, 'acc': avg_acc}
    print(f"  Average:   {avg_acc:.3f}")
    
    # weighted - audio gets more weight since it carries more info
    w_a, w_t = 0.7, 0.3
    weighted = w_a * audio_probs + w_t * text_probs
    w_preds = weighted.argmax(axis=1)
    w_acc = accuracy_score(y_true, w_preds)
    results['weighted'] = {'preds': w_preds, 'acc': w_acc}
    print(f"  Weighted:  {w_acc:.3f}")
    
    # max confidence - just trust whichever model is more sure about its answer
    mc_preds = []
    for i in range(len(y_true)):
        if audio_probs[i].max() >= text_probs[i].max():
            mc_preds.append(audio_probs[i].argmax())
        else:
            mc_preds.append(text_probs[i].argmax())
    mc_preds = np.array(mc_preds)
    mc_acc = accuracy_score(y_true, mc_preds)
    results['max_confidence'] = {'preds': mc_preds, 'acc': mc_acc}
    print(f"  Max Conf:  {mc_acc:.3f}")
    
    return results


def full_evaluation(data, early_preds, early_acc, late_results):
    y_true = data['test']['y']
    
    audio_preds = data['test']['audio_probs'].argmax(axis=1)
    audio_acc = accuracy_score(y_true, audio_preds)
    text_preds = data['test']['text_probs'].argmax(axis=1)
    text_acc = accuracy_score(y_true, text_preds)
    
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    
    all_models = {
        'Audio CNN': {'preds': audio_preds, 'acc': audio_acc},
        'Text RNN': {'preds': text_preds, 'acc': text_acc},
        'Early Fusion': {'preds': early_preds, 'acc': early_acc},
        'Late: Average': late_results['average'],
        'Late: Weighted': late_results['weighted'],
        'Late: Max Conf': late_results['max_confidence'],
    }
    
    print(f"\n{'Model':<20s} {'Acc':>6s}")
    print("-" * 28)
    for name, res in all_models.items():
        print(f"{name:<20s} {res['acc']:>6.3f}")
    
    # confusion matrices
    for name, key in [('Audio CNN', 'Audio CNN'), ('Text RNN', 'Text RNN'),
                      ('Early Fusion', 'Early Fusion'), ('Late Weighted', 'Late: Weighted')]:
        plot_confusion_matrix(
            y_true, all_models[key]['preds'], name,
            save_path=FIGURES_DIR / f'confusion_{name.lower().replace(" ", "_")}.png'
        )
    
    print("\n-- Audio CNN Report --")
    print(classification_report(y_true, audio_preds, target_names=EMOTION_LIST))
    
    # comparison chart
    plt.figure(figsize=(10, 5))
    names = list(all_models.keys())
    accs = [all_models[n]['acc'] for n in names]
    colors = ['#4CAF50' if a == max(accs) else '#2196F3' for a in accs]
    plt.bar(names, accs, color=colors)
    plt.ylabel('Test Accuracy')
    plt.title('Model Comparison')
    plt.xticks(rotation=30, ha='right')
    plt.ylim(0, max(accs) + 0.1)
    for i, a in enumerate(accs):
        plt.text(i, a + 0.01, f'{a:.3f}', ha='center')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # save results json
    results_dict = {name: float(res['acc']) for name, res in all_models.items()}
    with open(MODELS_DIR / 'final_results.json', 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    print(f"\nFigures saved to {FIGURES_DIR}")


def main():
    print("=" * 50)
    print("Fusion + Evaluation")
    print("=" * 50)
    
    print("\nLoading features...")
    data = load_features()
    
    early_preds, early_acc, _ = train_early_fusion(data)
    late_results = late_fusion(data)
    full_evaluation(data, early_preds, early_acc, late_results)
    
    print("\nDone! Optional: python bonus_augmentation.py")


if __name__ == '__main__':
    main()
