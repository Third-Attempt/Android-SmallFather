import sys
import numpy as np
import torch
import librosa

from models import AudioCNN
from utils import MODELS_DIR, SR, N_MELS, HOP_LEN, N_FFT, MAX_FRAMES, EMOTION_LIST, NUM_CLASSES

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def predict(audio_path):
    # load audio - librosa handles wav, mp3, mp4, m4a, flac etc
    y, _ = librosa.load(audio_path, sr=SR)
    y, _ = librosa.effects.trim(y, top_db=25)

    # make mel spectrogram (same as training)
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_mels=N_MELS, hop_length=HOP_LEN, n_fft=N_FFT
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < MAX_FRAMES:
        mel_db = np.pad(mel_db, ((0, 0), (0, MAX_FRAMES - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :MAX_FRAMES]

    # add batch + channel dims: (H, W) -> (1, 1, H, W)
    x = torch.FloatTensor(mel_db).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # load model and predict
    model = AudioCNN(n_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(MODELS_DIR / 'audio_cnn.pth', weights_only=True, map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = probs.argmax().item()
    confidence = probs[pred_idx].item() * 100

    print(f"\nPredicted emotion: {EMOTION_LIST[pred_idx]} ({confidence:.1f}% confidence)")
    print("\nAll probabilities:")
    for i, emo in enumerate(EMOTION_LIST):
        bar = "█" * int(probs[i].item() * 30)
        print(f"  {emo:>10s}: {probs[i].item()*100:5.1f}% {bar}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <audio_file>")
        print("Supports: wav, mp3, mp4, m4a, flac, ogg etc")
        sys.exit(1)

    predict(sys.argv[1])
