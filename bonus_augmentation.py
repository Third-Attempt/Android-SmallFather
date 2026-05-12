import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import librosa
import json
import matplotlib.pyplot as plt

from models import AudioCNN
from utils import (
    FEATURES_DIR, MODELS_DIR, FIGURES_DIR, NUM_CLASSES,
    SR, N_MELS, HOP_LEN, N_FFT, MAX_FRAMES,
    plot_training_curves
)

BS = 32
LR = 1e-3
MAX_EPOCHS = 50
PATIENCE = 10
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def add_noise(y, snr_db=15):
    # simulate background noise, lower SNR = more noise
    rms_sig = np.sqrt(np.mean(y ** 2))
    rms_noise = rms_sig / (10 ** (snr_db / 20))
    noise = np.random.normal(0, rms_noise, len(y))
    return y + noise


def pitch_shift(y, sr, n_steps=2):
    # shift pitch up/down without changing speed
    return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)


def time_stretch(y, rate=1.1):
    # speed up/slow down without changing pitch
    return librosa.effects.time_stretch(y=y, rate=rate)


def audio_to_mel(y, sr=SR):
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LEN, n_fft=N_FFT
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    if mel_db.shape[1] < MAX_FRAMES:
        mel_db = np.pad(mel_db, ((0, 0), (0, MAX_FRAMES - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :MAX_FRAMES]
    return mel_db


def create_augmented_data():
    # generate 3 augmented versions per clip -> 4x data
    orig_X = np.load(FEATURES_DIR / 'mel_train_X.npy')
    orig_y = np.load(FEATURES_DIR / 'mel_train_y.npy')
    
    from utils import load_dataset, actor_split
    df = load_dataset()
    train_df, _, _ = actor_split(df)
    
    aug_specs = []
    aug_labels = []
    
    print("Augmenting training data...")
    for _, row in tqdm(train_df.iterrows(), total=len(train_df)):
        y, sr = librosa.load(row['filepath'], sr=SR)
        y, _ = librosa.effects.trim(y, top_db=25)
        label = row['emotion_idx']
        
        # noise
        aug_specs.append(audio_to_mel(add_noise(y, snr_db=15)))
        aug_labels.append(label)
        
        # pitch
        aug_specs.append(audio_to_mel(pitch_shift(y, sr, n_steps=2)))
        aug_labels.append(label)
        
        # speed
        aug_specs.append(audio_to_mel(time_stretch(y, rate=1.1)))
        aug_labels.append(label)
    
    aug_X = np.array(aug_specs, dtype=np.float32)
    aug_y = np.array(aug_labels, dtype=np.int64)
    
    combined_X = np.concatenate([orig_X, aug_X])
    combined_y = np.concatenate([orig_y, aug_y])
    print(f"Original: {orig_X.shape[0]} -> Augmented: {combined_X.shape[0]}")
    return combined_X, combined_y


def train_aug_model(train_X, train_y):
    train_X = train_X[:, np.newaxis, :, :]
    
    val_X = np.load(FEATURES_DIR / 'mel_val_X.npy')[:, np.newaxis, :, :]
    val_y = np.load(FEATURES_DIR / 'mel_val_y.npy')
    
    train_dl = DataLoader(
        TensorDataset(torch.FloatTensor(train_X), torch.LongTensor(train_y)),
        batch_size=BS, shuffle=True
    )
    val_dl = DataLoader(
        TensorDataset(torch.FloatTensor(val_X), torch.LongTensor(val_y)),
        batch_size=BS
    )
    
    model = AudioCNN(n_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, patience=5, factor=0.5)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = float('inf')
    wait = 0
    
    print(f"\nTraining augmented model...\n")
    
    for ep in range(MAX_EPOCHS):
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optim.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optim.step()
            t_loss += loss.item() * len(yb)
            t_correct += (out.argmax(1) == yb).sum().item()
            t_total += len(yb)
        
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                loss = criterion(out, yb)
                v_loss += loss.item() * len(yb)
                v_correct += (out.argmax(1) == yb).sum().item()
                v_total += len(yb)
        
        tl, vl = t_loss / t_total, v_loss / v_total
        ta, va = t_correct / t_total, v_correct / v_total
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
            torch.save(model.state_dict(), MODELS_DIR / 'audio_cnn_augmented.pth')
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stopping at epoch {ep+1}")
                break
    
    plot_training_curves(history, 'Audio CNN (Augmented)',
                        save_path=FIGURES_DIR / 'augmented_training_curves.png')
    
    # test
    model.load_state_dict(torch.load(MODELS_DIR / 'audio_cnn_augmented.pth', weights_only=True))
    model.eval()
    test_X = np.load(FEATURES_DIR / 'mel_test_X.npy')[:, np.newaxis, :, :]
    test_y = np.load(FEATURES_DIR / 'mel_test_y.npy')
    
    with torch.no_grad():
        preds = model(torch.FloatTensor(test_X).to(DEVICE)).argmax(1).cpu().numpy()
    
    return accuracy_score(test_y, preds), history


def main():
    print("=" * 50)
    print("Bonus: Data Augmentation")
    print("=" * 50)
    
    with open(MODELS_DIR / 'audio_results.json') as f:
        orig_acc = json.load(f)['test_accuracy']
    
    aug_X, aug_y = create_augmented_data()
    aug_acc, _ = train_aug_model(aug_X, aug_y)
    
    print(f"\n{'='*40}")
    print(f"Original:  {orig_acc:.3f}")
    print(f"Augmented: {aug_acc:.3f}")
    print(f"Diff:      {aug_acc - orig_acc:+.3f}")
    print(f"{'='*40}")
    
    # comparison plot
    plt.figure(figsize=(6, 4))
    plt.bar(['Original', 'Augmented'], [orig_acc, aug_acc],
            color=['#2196F3', '#4CAF50'], width=0.5)
    plt.ylabel('Test Accuracy')
    plt.title('Augmentation Effect')
    plt.ylim(0, max(orig_acc, aug_acc) + 0.15)
    for i, a in enumerate([orig_acc, aug_acc]):
        plt.text(i, a + 0.01, f'{a:.3f}', ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'augmentation_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    with open(MODELS_DIR / 'augmentation_results.json', 'w') as f:
        json.dump({
            'original_acc': float(orig_acc),
            'augmented_acc': float(aug_acc),
            'diff': float(aug_acc - orig_acc)
        }, f, indent=2)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
