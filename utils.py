import os
import glob
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# emotion labels from RAVDESS docs
EMOTION_MAP = {
    '01': 'neutral',  '02': 'calm',     '03': 'happy',   '04': 'sad',
    '05': 'angry',    '06': 'fearful',  '07': 'disgust', '08': 'surprised'
}
EMOTION_LIST = list(EMOTION_MAP.values())
NUM_CLASSES = len(EMOTION_LIST)

# paths
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / 'data'
OUTPUT_DIR = PROJECT_DIR / 'outputs'
FIGURES_DIR = OUTPUT_DIR / 'figures'
MODELS_DIR = OUTPUT_DIR / 'models'
FEATURES_DIR = OUTPUT_DIR / 'features'
TRANSCRIPTS_PATH = OUTPUT_DIR / 'transcripts.csv'

for d in [DATA_DIR, FIGURES_DIR, MODELS_DIR, FEATURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# audio constants
SR = 22050  # standard for speech stuff
N_MELS = 128
HOP_LEN = 512
N_FFT = 2048
MAX_DUR = 3.0  # most ravdess clips are around this
MAX_FRAMES = int(np.ceil(MAX_DUR * SR / HOP_LEN))


def parse_filename(fpath):
    # RAVDESS format: Modality-VocalChannel-Emotion-Intensity-Statement-Rep-Actor.wav
    name = Path(fpath).stem
    parts = name.split('-')
    return {
        'filepath': str(fpath),
        'emotion_code': parts[2],
        'emotion': EMOTION_MAP[parts[2]],
        'emotion_idx': int(parts[2]) - 1,
        'intensity': int(parts[3]),
        'statement': int(parts[4]),
        'actor': int(parts[6])
    }


def load_dataset(data_dir=None):
    if data_dir is None:
        data_dir = DATA_DIR
    
    wav_files = sorted(glob.glob(str(data_dir / '**/*.wav'), recursive=True))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files in {data_dir}. Run preprocess.py first")
    
    df = pd.DataFrame([parse_filename(f) for f in wav_files])
    print(f"Loaded {len(df)} files from {df['actor'].nunique()} actors")
    return df


def actor_split(df):
    # split by actor to avoid data leakage
    # if we split randomly, model could just memorize voices
    train = df[df['actor'].between(1, 18)].reset_index(drop=True)
    val   = df[df['actor'].between(19, 22)].reset_index(drop=True)
    test  = df[df['actor'].between(23, 24)].reset_index(drop=True)
    
    print(f"Split - Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test


def extract_mel_spectrogram(fpath):
    # load -> trim silence -> mel spec -> dB scale -> pad/truncate
    y, _ = librosa.load(fpath, sr=SR)
    y, _ = librosa.effects.trim(y, top_db=25)
    
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_mels=N_MELS, hop_length=HOP_LEN, n_fft=N_FFT
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)  # log scale, matches how we hear
    
    if mel_db.shape[1] < MAX_FRAMES:
        pad = MAX_FRAMES - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad)), mode='constant')
    else:
        mel_db = mel_db[:, :MAX_FRAMES]
    
    return mel_db


def plot_class_distribution(df, save_path=None):
    plt.figure(figsize=(10, 5))
    counts = df['emotion'].value_counts().reindex(EMOTION_LIST)
    plt.bar(counts.index, counts.values, color=sns.color_palette("husl", NUM_CLASSES))
    plt.xlabel('Emotion')
    plt.ylabel('Count')
    plt.title('RAVDESS Emotion Distribution')
    plt.xticks(rotation=45)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_sample_spectrograms(df, save_path=None):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i, emo in enumerate(EMOTION_LIST):
        ax = axes[i // 4, i % 4]
        sample = df[df['emotion'] == emo].iloc[0]
        mel = extract_mel_spectrogram(sample['filepath'])
        librosa.display.specshow(mel, sr=SR, hop_length=HOP_LEN,
                                 x_axis='time', y_axis='mel', ax=ax)
        ax.set_title(emo.capitalize())
        ax.set_xlabel('')
        ax.set_ylabel('')
    plt.suptitle('Sample Mel Spectrograms', fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_curves(history, title, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history['train_loss'], label='Train')
    ax1.plot(history['val_loss'], label='Val')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.set_title(f'{title} - Loss'); ax1.legend()
    
    ax2.plot(history['train_acc'], label='Train')
    ax2.plot(history['val_acc'], label='Val')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy')
    ax2.set_title(f'{title} - Accuracy'); ax2.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, title, save_path=None):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=EMOTION_LIST, yticklabels=EMOTION_LIST)
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.title(f'Confusion Matrix - {title}')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
