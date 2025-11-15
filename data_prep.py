import os
import pandas as pd
from datasets import Dataset, Audio

def prepare_dataset_from_csv(csv_path, audio_column="path", text_column="transcription", sample_rate=16000):
    df = pd.read_csv(csv_path)

    # Ensure text is lowercase and trimmed
    df[text_column] = df[text_column].astype(str).str.lower().str.strip()

    ds = Dataset.from_pandas(df)
    ds = ds.cast_column(audio_column, Audio(sampling_rate=sample_rate))
    return ds

if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to metadata CSV")
    parser.add_argument("--out", default="data/ds.arrow", help="Output path to save prepared dataset")
    args = parser.parse_args()

    ds = prepare_dataset_from_csv(args.csv)

    # Save dataset in arrow format
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ds.save_to_disk(args.out)
    print("Saved prepared dataset to", args.out)
