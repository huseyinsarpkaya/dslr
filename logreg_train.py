"""Modeli eğitir ve ağırlıkları weights.json dosyasına kaydeder."""
import json
import sys

from common import HOUSE_COLUMN, load_training_set
from model import accuracy, predict, train

WEIGHTS_FILE = "weights.json"


def main():
    if len(sys.argv) != 2:
        sys.exit("Kullanım: python logreg_train.py <dataset_train.csv>")
    df = load_training_set(sys.argv[1])
    houses = df[HOUSE_COLUMN].tolist()
    model = train(df, houses, verbose=True)
    try:
        with open(WEIGHTS_FILE, "w") as file:
            json.dump(model, file, indent=2)
    except OSError as error:
        sys.exit(f"Hata: ağırlıklar yazılamadı: {error}")
    print(f"\nEğitim verisindeki doğruluk: "
          f"%{100 * accuracy(predict(df, model), houses):.2f}")
    print(f"Ağırlıklar {WEIGHTS_FILE} dosyasına kaydedildi.")


if __name__ == "__main__":
    main()
