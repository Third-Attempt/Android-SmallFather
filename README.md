# Android SmallFather 

> Version 5.25

Multimodal emotion recognition using audio (CNN on mel spectrograms) and text (BiLSTM on Whisper transcripts). Trained on RAVDESS.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run in order:

```bash
python preprocess.py       # download data, generate spectrograms, transcribe
python train_audio.py      # train audio CNN
python train_text.py       # train text BiLSTM
python fusion_and_eval.py  # early + late fusion, evaluation
python bonus_augmentation.py  # optional: augmentation experiments
```

Results and figures are saved to `outputs/`.

### Try it on your own audio

Once the model is trained (steps above), you can predict the emotion of any audio file:

```bash
python predict.py your_file.wav
```

**What it does**: Loads your audio → converts it to a mel spectrogram (same way as training) → runs it through the trained Audio CNN → gives you the predicted emotion with confidence scores.

**Supported formats**: wav, mp3, mp4, m4a, flac, ogg — basically anything librosa can read.

**Things to keep in mind**:
- The model needs to be trained first (`outputs/models/audio_cnn.pth` must exist)
- Works best on short clips (~3 seconds of speech)
- Trained on acted/exaggerated emotions, so it might not be super accurate on casual everyday speech
- Only does audio-based prediction (text model wasn't useful on this dataset)

**Example output**:
```
Predicted emotion: angry (87.3% confidence)

All probabilities:
   neutral:   1.2% █
      calm:   0.8%
     happy:   3.5% █
       sad:   0.4%
     angry:  87.3% ██████████████████████████
   fearful:   4.1% █
   disgust:   2.0% █
 surprised:   0.7%
```

## Project Structure

```
├── models.py              # AudioCNN, TextRNN, EarlyFusionNet
├── utils.py               # data loading, splitting, plotting
├── preprocess.py          # download + preprocess RAVDESS
├── train_audio.py         # train audio model
├── train_text.py          # train text model
├── fusion_and_eval.py     # fusion strategies + evaluation
├── predict.py             # run inference on any audio file
├── bonus_augmentation.py  # data augmentation experiments
├── REPORT.md              # full report with results
└── outputs/
    ├── figures/           # training curves, confusion matrices
    ├── models/            # saved model weights + results json
    └── features/          # precomputed spectrograms + features
```

See [REPORT.md](REPORT.md) for full results and analysis.
