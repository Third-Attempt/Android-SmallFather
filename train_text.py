import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
import json
import re

from models import TextRNN
from utils import (
    FEATURES_DIR, MODELS_DIR, FIGURES_DIR, TRANSCRIPTS_PATH,
    NUM_CLASSES, plot_training_curves
)

BS = 32
LR = 1e-3
MAX_EPOCHS = 50
PATIENCE = 10
MAX_SEQ_LEN = 20  # ravdess sentences are short

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', '', text)
    return text


def build_vocab(texts):
    # only from training data so we dont leak info from val/test
    counts = Counter()
    for t in texts:
        counts.update(t.split())
    
    vocab = {'<PAD>': 0, '<UNK>': 1}  # 0 = padding, 1 = unknown words
    for word, _ in counts.most_common():
        vocab[word] = len(vocab)
    
    print(f"  Vocab size: {len(vocab)}")
    return vocab


def tokenize(text, vocab, max_len=MAX_SEQ_LEN):
    words = text.split()
    ids = [vocab.get(w, vocab['<UNK>']) for w in words]
    
    # pad or truncate
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    return ids


def prepare_text_data():
    df = pd.read_csv(TRANSCRIPTS_PATH)
    df['clean_text'] = df['transcript'].apply(clean_text)
    
    print("\nSample transcripts:")
    for _, row in df.head(3).iterrows():
        print(f"  [{row['emotion']:>10s}] {row['transcript']}")
    
    # ravdess only uses 2 sentences so text wont help much
    unique = df['clean_text'].nunique()
    print(f"\nUnique transcripts: {unique} (out of {len(df)})")
    
    # same actor split as audio
    train_df = df[df['actor'].between(1, 18)].reset_index(drop=True)
    val_df = df[df['actor'].between(19, 22)].reset_index(drop=True)
    test_df = df[df['actor'].between(23, 24)].reset_index(drop=True)
    
    vocab = build_vocab(train_df['clean_text'].tolist())
    
    data = {}
    for name, sdf in [('train', train_df), ('val', val_df), ('test', test_df)]:
        tokens = [tokenize(t, vocab) for t in sdf['clean_text']]
        X = torch.LongTensor(tokens)
        y = torch.LongTensor(sdf['emotion_idx'].values)
        data[name] = {'X': X, 'y': y}
        print(f"  {name}: {X.shape}")
    
    return data, vocab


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
    print("Training Text RNN (BiLSTM)")
    print("=" * 50)
    
    print("\nLoading transcripts...")
    data, vocab = prepare_text_data()
    
    train_dl = DataLoader(
        TensorDataset(data['train']['X'], data['train']['y']),
        batch_size=BS, shuffle=True
    )
    val_dl = DataLoader(
        TensorDataset(data['val']['X'], data['val']['y']),
        batch_size=BS
    )
    
    cw = compute_class_weight('balanced', classes=np.arange(NUM_CLASSES),
                              y=data['train']['y'].numpy())
    weights = torch.FloatTensor(cw).to(DEVICE)
    
    model = TextRNN(vocab_size=len(vocab), n_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode='min', patience=5, factor=0.5,
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nParams: {n_params:,}")
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = float('inf')
    wait = 0
    
    print(f"\nTraining (max {MAX_EPOCHS} epochs)...\n")
    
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
            torch.save({
                'model_state_dict': model.state_dict(),
                'vocab': vocab,
                'vocab_size': len(vocab)
            }, MODELS_DIR / 'text_rnn.pth')
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"\nEarly stopping at epoch {ep+1}")
                break
    
    plot_training_curves(history, 'Text RNN',
                        save_path=FIGURES_DIR / 'text_training_curves.png')
    
    # load best
    ckpt = torch.load(MODELS_DIR / 'text_rnn.pth', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    
    test_dl = DataLoader(
        TensorDataset(data['test']['X'], data['test']['y']), batch_size=BS
    )
    test_loss, test_acc = evaluate(model, test_dl, criterion)
    print(f"\nTest Accuracy: {test_acc:.3f}")
    
    # features for fusion
    print("\nExtracting features...")
    for split in ['train', 'val', 'test']:
        f = extract_features(model, data[split]['X'])
        np.save(FEATURES_DIR / f'text_feat_{split}.npy', f)
        print(f"  {split}: {f.shape}")
    
    # save probs for late fusion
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
        np.save(FEATURES_DIR / f'text_probs_{split}.npy', probs_arr)
        
        preds = probs_arr.argmax(axis=1)
        acc = (preds == data[split]['y'].numpy()).mean()
        results[split] = float(acc)
    
    with open(MODELS_DIR / 'text_results.json', 'w') as f:
        json.dump({
            'test_accuracy': test_acc,
            'split_accuracies': results,
            'best_val_loss': best_val_loss,
            'epochs_trained': len(history['train_loss']),
            'vocab_size': len(vocab),
            'history': history
        }, f, indent=2)
    
    print("\nText RNN done! Next: python fusion_and_eval.py")


if __name__ == '__main__':
    main()
