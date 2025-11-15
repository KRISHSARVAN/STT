import os
import pandas as pd
import torch
import soundfile as sf
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchaudio.transforms import MelSpectrogram, Resample
import torch.nn.functional as F


class SpeechDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.paths = df["path"].tolist()
        self.texts = df["transcription"].tolist()
        self.char_map = {c: i+1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz '")}
        self.inv_char_map = {v: k for k, v in self.char_map.items()}
        self.mel = MelSpectrogram(sample_rate=16000, n_mels=64)

    def text_to_int(self, text):
        return torch.tensor([self.char_map[c] for c in text.lower() if c in self.char_map])

    def __getitem__(self, idx):
        audio_path = self.paths[idx]

        speech, sr = sf.read(audio_path)
        speech = torch.tensor(speech, dtype=torch.float32)

        # Stereo → mono
        if speech.ndim > 1:
            speech = speech.mean(dim=1)

        # Resample if needed
        if sr != 16000:
            speech = Resample(sr, 16000)(speech)

        mel = self.mel(speech)
        label = self.text_to_int(self.texts[idx])

        return mel.T, label

    def __len__(self):
        return len(self.paths)

def collate_fn(batch):
    inputs = [b[0] for b in batch]
    labels = [b[1] for b in batch]

    input_lengths = torch.tensor([i.size(0) for i in inputs])
    label_lengths = torch.tensor([l.size(0) for l in labels])

    inputs_padded = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
    labels_padded = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True)

    return inputs_padded, labels_padded, input_lengths, label_lengths


#CNN + BiLSTM + CTC)
class OfflineSTT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.ReLU()
        )
        self.lstm = nn.LSTM(128, 256, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256 * 2, vocab_size)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.cnn(x)
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = self.fc(x)
        return x


def train(csv_path, epochs=5, batch_size=4):
    dataset = SpeechDataset(csv_path)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True)

    model = OfflineSTT(vocab_size=1 + len(dataset.char_map))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for mel, labels, in_len, lb_len in loader:
            mel, labels = mel.to(device), labels.to(device)

            logits = model(mel)
            log_probs = F.log_softmax(logits, dim=-1)

            loss = criterion(
                log_probs.transpose(0, 1),
                labels,
                in_len,
                lb_len
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "offline_stt.pth")
    print("Training complete → offline_stt.pth saved!")


if __name__ == "__main__":
    train("data/metadata.csv")