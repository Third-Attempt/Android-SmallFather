# Android SmallFather — Multimodal Emotion Recognition

> Version 5.25

Emotion recognition system that classifies how someone is feeling from their voice. Uses two approaches — analyzing audio with a CNN, and analyzing what they said with a BiLSTM — then combines both using fusion.

Dataset: [RAVDESS](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)

## The Dataset

RAVDESS has 2,880 audio clips from 24 actors expressing 8 emotions — neutral, calm, happy, sad, angry, fearful, disgust, surprised. Each clip is around 3 seconds.

![Class Distribution](outputs/figures/class_distribution.png)

Classes are mostly balanced except neutral which has half the samples (only recorded at normal intensity, not strong). Used class weights during training to handle this.

One catch though — the actors only say 2 sentences: "Kids are talking by the door" and "Dogs are sitting by the door". So the text is the same regardless of emotion. Built a text model anyway to try fusion, but this was always going to limit how useful it could be.

### Why actor-wise splitting

If you split randomly, the same actor ends up in both train and test. The model can just memorize voices instead of actually learning emotions. Splitting by actor forces it to work on speakers it has never heard before.

- Train: actors 1-18 (~2160 clips)
- Val: actors 19-22 (~480 clips)
- Test: actors 23-24 (~240 clips)

## Architecture

```
Audio (.wav) ──> Mel Spectrogram ──> CNN ──> 128-d features ──┐
                                                               ├──> Fusion ──> Prediction
Audio (.wav) ──> Whisper ──> BiLSTM ──> 128-d features ───────┘
```

### Audio CNN

3 convolutional blocks (Conv2d + BatchNorm + ReLU + Pooling), then FC layers that compress to a 128-dim vector. Used AdaptiveAvgPool2d so input size doesn't matter. Dropout 0.3 to keep overfitting in check since the dataset is small.

~651k parameters

### Text BiLSTM

Whisper transcribes the audio, then it goes through an embedding layer (64-dim, small vocab) into a 2-layer bidirectional LSTM. Takes the final hidden states from both directions, concatenates them, and passes through FC layers to get a 128-dim vector.

~631k parameters

### Fusion

**Early fusion**: Concatenate the 128-d audio and text features → train a small FC classifier on the combined 256-d vector.

**Late fusion** (3 strategies):
- Average: (audio_probs + text_probs) / 2
- Weighted: 0.7 × audio + 0.3 × text
- Max confidence: use whichever model is more sure

## Training

| | |
|---|---|
| Optimizer | Adam, lr=1e-3 |
| Scheduler | ReduceLROnPlateau |
| Loss | CrossEntropy + class weights |
| Early stopping | patience = 10 |
| Batch size | 32 |

Audio preprocessing: load at 22050 Hz → trim silence → 128-band mel spectrogram → dB scale → pad/truncate to fixed size

Text preprocessing: Whisper transcription → lowercase, remove punctuation → tokenize → pad to length 20

## Results

| Model | Test Accuracy |
|-------|:---:|
| **Audio CNN** | **46.7%** |
| Text RNN | 13.3% |
| Early Fusion | 43.3% |
| Late: Average | 46.7% |
| Late: Weighted | 46.7% |
| Late: Max Conf | 46.7% |

![Model Comparison](outputs/figures/model_comparison.png)

Random chance is 12.5% (8 classes), so the audio model is clearly picking up on real patterns. Text model sitting at random chance is expected given the dataset.

### Training curves

Audio CNN converges around epoch 7, starts overfitting after that. Early stopping kicks in at 17.

![Audio Training](outputs/figures/audio_training_curves.png)

Text RNN loss stays flat near ~2.08 (which is log(8), basically random guessing). Not surprising — can't learn emotions from identical sentences.

![Text Training](outputs/figures/text_training_curves.png)

### Confusion matrices

![Audio CM](outputs/figures/confusion_audio_cnn.png)

Surprised and disgust are the easiest to get right — they have pretty distinct sounds. Sad and angry are harder. Calm and neutral get confused with each other a lot, which makes sense since they do sound similar.

![Text CM](outputs/figures/confusion_text_rnn.png)

Text model just predicts one class for almost everything.

### Why fusion didn't help here

Late fusion matches audio-only because the text probabilities are basically uniform — they don't push predictions either way. Early fusion actually does slightly worse (43.3%) since the noisy text features end up confusing the classifier.

In a real scenario with varied speech, text would carry useful emotion signal and fusion would actually make a difference. RAVDESS just isn't built for that.

## Bonus: Data Augmentation

Tried augmenting the training audio:
- Gaussian noise (SNR=15dB)
- Pitch shift (+2 semitones)
- Time stretch (1.1x speed)

4x'd the training data, but accuracy stayed the same. The core challenge here is generalizing to new voices, and more augmented data from existing actors doesn't really solve that.

![Augmentation](outputs/figures/augmentation_comparison.png)

## What could be better

- Something like wav2vec or HuBERT for audio features — they're pretrained on lots of speech so they'd probably generalize better
- SpecAugment for training (randomly masking parts of spectrograms)
- A dataset where people actually say different things based on emotion
- Some kind of attention for fusion instead of just concatenating

## Acknowledgments

Most of the concepts here were new to me — CNNs on spectrograms, LSTMs, fusion strategies, Whisper for transcription, etc. Used Gemini and Claude throughout the project for help, both for understanding the theory and for getting the implementation right. They helped a lot with debugging and figuring out the right training setup and in making a better report and readme file as I'm not experienced with markdown.
