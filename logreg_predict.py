"""Kaydedilmiş ağırlıklarla binaları tahmin eder ve houses.csv üretir."""
import json
import math
import sys

from common import COURSES, HOUSE_COLUMN, HOUSES, load_dataset
from model import predict

OUTPUT_FILE = "houses.csv"


def are_numbers(values):
    return all(isinstance(v, (int, float)) and math.isfinite(v)
               for v in values)


def load_model(path):
    """Ağırlık dosyasını okur ve tahminde kullanılabilir olduğunu denetler."""
    try:
        with open(path) as file:
            model = json.load(file)
        size = len(model["features"])
        valid = (size == len(model["means"]) == len(model["stds"])
                 and all(name in COURSES for name in model["features"])
                 and are_numbers(model["means"])
                 and are_numbers(model["stds"])
                 and all(std > 0 for std in model["stds"])
                 and sorted(model["weights"]) == HOUSES
                 and all(len(theta) == size + 1 and are_numbers(theta)
                         for theta in model["weights"].values()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        sys.exit(f"Hata: ağırlık dosyası okunamadı: {error!r}")
    if not valid:
        sys.exit("Hata: ağırlık dosyası bozuk, logreg_train.py ile "
                 "yeniden oluştur.")
    return model


def main():
    if len(sys.argv) != 3:
        sys.exit("Kullanım: python logreg_predict.py <dataset_test.csv> "
                 "<weights.json>")
    model = load_model(sys.argv[2])
    df = load_dataset(sys.argv[1], ["Index"] + model["features"])
    predictions = predict(df, model)
    try:
        with open(OUTPUT_FILE, "w") as file:
            file.write(f"Index,{HOUSE_COLUMN}\n")
            for index, house in zip(df["Index"], predictions):
                file.write(f"{index},{house}\n")
    except OSError as error:
        sys.exit(f"Hata: tahminler yazılamadı: {error}")
    print(f"{len(predictions)} tahmin {OUTPUT_FILE} dosyasına kaydedildi.")


if __name__ == "__main__":
    main()
