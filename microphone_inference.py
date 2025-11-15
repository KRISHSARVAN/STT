import argparse
import torch
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
from train import OfflineSTT, SpeechDataset


def greedy_decode(logits, inv_char_map):
    pred_ids = torch.argmax(logits, dim=-1)
    prev = None
    text = ""
    for idx in pred_ids:
        idx = int(idx.item())
        if idx != 0 and idx != prev:
            text += inv_char_map.get(idx, "")
        prev = idx
    return text.strip()

def record_audio(seconds=4, sample_rate=16000):
    print(f"\n🎤 Recording for {seconds} seconds...")
    recording = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    print("Recording complete!\n")
    return recording.flatten()

def transcribe_audio(model_path, audio_data, dataset):
    speech = torch.tensor(audio_data, dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = OfflineSTT(vocab_size=1 + len(dataset.char_map))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Convert to tensor
    speech = torch.tensor(audio_data, dtype=torch.float32)

    # Mel spectrogram
    mel = dataset.mel(speech)  # (mel, time)
    mel = mel.T.unsqueeze(0).to(device)  # (1, time, mel)

    with torch.no_grad():
        logits = model(mel)[0]

    # Decode
    text = greedy_decode(logits, dataset.inv_char_map)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="offline_stt.pth")
    parser.add_argument("--csv", default="data/metadata.csv")
    parser.add_argument("--seconds", type=int, default=4, help="Recording duration")
    args = parser.parse_args()
    
    dataset = SpeechDataset(args.csv)

    # Record audio
    audio = record_audio(seconds=args.seconds)

    # Transcribe
    text = transcribe_audio(args.model_path, audio, dataset)

    print("\n📝 Transcription:", text)
