import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from utils import (
    load_dataset, actor_split, extract_mel_spectrogram,
    plot_class_distribution, plot_sample_spectrograms,
    DATA_DIR, FIGURES_DIR, FEATURES_DIR, TRANSCRIPTS_PATH
)


def download_data():
    import kagglehub  # only import if we actually need it
    
    wav_count = len(list(DATA_DIR.rglob('*.wav')))
    if wav_count > 0:
        print(f"Data already exists ({wav_count} files), skipping download")
        return
    
    print("Downloading RAVDESS from Kaggle...")
    path = kagglehub.dataset_download("uwrfkaggler/ravdess-emotional-speech-audio")
    print(f"Downloaded to: {path}")
    
    src = Path(path)
    wav_files = list(src.rglob('*.wav'))
    if not wav_files:
        raise RuntimeError(f"No wav files found in {path}")
    
    import shutil
    for wav in tqdm(wav_files, desc="Copying files"):
        relative = wav.relative_to(src)
        dest = DATA_DIR / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(wav, dest)
    
    print(f"Copied {len(wav_files)} files to {DATA_DIR}")


def generate_spectrograms(df, split_name, split_df):
    # save as .npy so we dont recompute every time (librosa is slow)
    specs = []
    labels = []
    
    for _, row in tqdm(split_df.iterrows(), total=len(split_df),
                       desc=f"Spectrograms ({split_name})"):
        mel = extract_mel_spectrogram(row['filepath'])
        specs.append(mel)
        labels.append(row['emotion_idx'])
    
    X = np.array(specs, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    
    np.save(FEATURES_DIR / f'mel_{split_name}_X.npy', X)
    np.save(FEATURES_DIR / f'mel_{split_name}_y.npy', y)
    print(f"  {split_name}: X={X.shape}, y={y.shape}")


def transcribe_audio(df):
    # use whisper to get text transcripts
    # note: RAVDESS only has 2 sentences so text wont help much
    if TRANSCRIPTS_PATH.exists():
        print(f"Transcripts already exist, skipping")
        return pd.read_csv(TRANSCRIPTS_PATH)
    
    import whisper
    print("Loading Whisper (base)...")  # base is ~150mb, good enough for clear speech
    model = whisper.load_model("base")
    
    transcripts = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Transcribing"):
        try:
            result = model.transcribe(row['filepath'], language='en')
            text = result['text'].strip()
        except Exception as e:
            print(f"  Failed on {row['filepath']}: {e}")
            text = ""
        
        transcripts.append({
            'filepath': row['filepath'],
            'emotion_idx': row['emotion_idx'],
            'emotion': row['emotion'],
            'actor': row['actor'],
            'transcript': text
        })
    
    transcript_df = pd.DataFrame(transcripts)
    transcript_df.to_csv(TRANSCRIPTS_PATH, index=False)
    print(f"Saved {len(transcript_df)} transcripts")
    return transcript_df


def main():
    print("=" * 50)
    print("Preprocessing RAVDESS data")
    print("=" * 50)
    
    download_data()
    df = load_dataset()
    print(f"\nDataset: {df.shape}")
    print(f"Emotions: {df['emotion'].value_counts().to_dict()}")
    
    # eda plots
    print("\nGenerating plots...")
    plot_class_distribution(df, save_path=FIGURES_DIR / 'class_distribution.png')
    plot_sample_spectrograms(df, save_path=FIGURES_DIR / 'sample_spectrograms.png')
    
    # split by actor
    train_df, val_df, test_df = actor_split(df)
    
    # generate spectrograms
    print("\nComputing mel spectrograms...")
    for name, split in [('train', train_df), ('val', val_df), ('test', test_df)]:
        generate_spectrograms(df, name, split)
    
    # transcribe
    print("\nTranscribing with Whisper...")
    transcribe_audio(df)
    
    print("\nDone! Next: python train_audio.py")


if __name__ == '__main__':
    main()
