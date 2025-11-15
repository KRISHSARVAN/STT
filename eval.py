import argparse
import torch
import soundfile as sf
import pandas as pd
from jiwer import wer
from train import OfflineSTT, SpeechDataset 

def beam_decode(logits, inv_char_map):
    """
    Simplest greedy decoder.
    logits = (T, vocab_size)
    """
    pred_ids = torch.argmax(logits, dim=-1)
    prev = None
    text = ""

    for idx in pred_ids:
        idx = int(idx.item())
        if idx != 0 and idx != prev:
            text += inv_char_map.get(idx, "")
        prev = idx

    return text.strip()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Metadata CSV")
    parser.add_argument("--model_path", default="offline_stt.pth", help="Path to trained model")
    args = parser.parse_args()

    dataset = SpeechDataset(args.csv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = OfflineSTT(vocab_size=1 + len(dataset.char_map))
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    references = []
    predictions = []

    print("Evaluating model...")

    for i in range(len(dataset)):
        mel, label = dataset[i]
        audio_path = dataset.paths[i]

        # Load audio with soundfile
        speech, sr = sf.read(audio_path)
        speech = torch.tensor(speech, dtype=torch.float32)
        if speech.ndim > 1:
            speech = speech.mean(dim=1)

        mel, label = mel.unsqueeze(0).to(device), label.to(device)

        with torch.no_grad():
            logits = model(mel)[0] 

        # Decode prediction
        pred_text = beam_decode(logits, dataset.inv_char_map)
        true_text = "".join([dataset.inv_char_map[int(x)] for x in label])

        predictions.append(pred_text.lower().strip())
        references.append(true_text.lower().strip())

        print(f"[{i+1}/{len(dataset)}]")
        print("  True:", true_text)
        print("  Pred:", pred_text)
        print("")

    # Compute WER
    score = wer(references, predictions)
    print("\n===============================")
    print("WER:", score)
    print("===============================")