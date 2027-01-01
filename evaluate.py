"""Modelin görmediği öğrencilerdeki doğruluğunu ölçer (5 katlı doğrulama).

Veri 5 parçaya bölünür. Her turda 4 parçayla (%80) eğitilir, kalan parçayla
(%20) test edilir. Böylece her öğrenci tam bir kez test edilmiş olur.
"""
import random

from common import HOUSE_COLUMN, dataset_argument, load_training_set
from model import accuracy, predict, train

FOLDS = 5
SEED = 42


def main():
    df = load_training_set(dataset_argument("evaluate.py"))
    order = list(range(len(df)))
    random.Random(SEED).shuffle(order)

    all_predictions = []
    all_houses = []
    for fold in range(FOLDS):
        test_rows = order[fold::FOLDS]
        held_out = set(test_rows)
        train_rows = [i for i in order if i not in held_out]
        train_df, test_df = df.iloc[train_rows], df.iloc[test_rows]
        model = train(train_df, train_df[HOUSE_COLUMN].tolist())
        predictions = predict(test_df, model)
        houses = test_df[HOUSE_COLUMN].tolist()
        print(f"Tur {fold + 1}: %{100 * accuracy(predictions, houses):.2f}")
        all_predictions += predictions
        all_houses += houses
    print(f"Toplam doğruluk: %{100 * accuracy(all_predictions, all_houses):.2f}")


if __name__ == "__main__":
    main()
