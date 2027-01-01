"""One-vs-all lojistik regresyon: veri hazırlığı, eğitim ve tahmin."""
import numpy as np

from common import HOUSES
from stats import clean, ft_mean, ft_std

# Pair plot'a göre seçilen dersler. Elenenler:
# - Arithmancy, Care of Magical Creatures: dört binada da aynı dağılıyor.
# - Defense Against the Dark Arts: Astronomy ile aynı bilgiyi taşıyor (r = -1).
FEATURES = [
    "Astronomy", "Herbology", "Divination", "Muggle Studies", "Ancient Runes",
    "History of Magic", "Transfiguration", "Potions", "Charms", "Flying",
]
LEARNING_RATE = 0.1
ITERATIONS = 1000


def sigmoid(z):
    """Herhangi bir sayıyı 0 ile 1 arasında bir olasılığa çevirir."""
    return 1 / (1 + np.exp(-z))


def compute_scaling(df):
    """Her dersin ortalamasını ve standart sapmasını hesaplar."""
    means = []
    stds = []
    for name in FEATURES:
        values = clean(df[name])
        means.append(ft_mean(values))
        stds.append(ft_std(values))
    return means, stds


def prepare(df, features, means, stds):
    """Notları modele hazırlar: eksikleri doldur, ölçekle, bias ekle."""
    columns = [np.ones(len(df))]
    for name, mean, std in zip(features, means, stds):
        values = df[name].to_numpy(dtype=float)
        values = np.where(np.isnan(values), mean, values)
        columns.append((values - mean) / std)
    return np.column_stack(columns)


def cost(h, y):
    """J(θ): tahminler gerçeğe yaklaştıkça küçülen hata."""
    eps = 1e-15  # log(0) hatasını önler
    return -np.sum(y * np.log(h + eps)
                   + (1 - y) * np.log(1 - h + eps)) / len(y)


def train_one_house(X, y, log=None):
    """Tek bir bina için gradient descent ile ağırlıkları (θ) bulur."""
    m = len(y)
    theta = np.zeros(X.shape[1])
    for i in range(ITERATIONS):
        h = sigmoid(X @ theta)
        if log and i % 200 == 0:
            log(i, cost(h, y))
        gradient = X.T @ (h - y) / m
        theta = theta - LEARNING_RATE * gradient
    if log:
        log(ITERATIONS, cost(sigmoid(X @ theta), y))
    return theta


def train(df, houses, verbose=False):
    """Her bina için ayrı bir model eğitir ve kaydedilecek sözlüğü döndürür."""
    means, stds = compute_scaling(df)
    X = prepare(df, FEATURES, means, stds)
    weights = {}
    for house in HOUSES:
        log = None
        if verbose:
            print(f"\n{house}")

            def log(i, value):
                print(f"  tekrar {i:>5}  hata {value:.6f}")
        y = np.array([1.0 if h == house else 0.0 for h in houses])
        weights[house] = train_one_house(X, y, log).tolist()
    return {"features": FEATURES, "means": means, "stds": stds,
            "weights": weights}


def predict(df, model):
    """Her öğrenciye, olasılığı en yüksek çıkan binayı atar."""
    X = prepare(df, model["features"], model["means"], model["stds"])
    probabilities = {house: sigmoid(X @ np.array(theta))
                     for house, theta in model["weights"].items()}
    predictions = []
    for i in range(len(df)):
        best_house = None
        best_probability = -1.0
        for house, values in probabilities.items():
            if values[i] > best_probability:
                best_house = house
                best_probability = values[i]
        predictions.append(best_house)
    return predictions


def accuracy(predictions, truth):
    correct = 0
    for predicted, actual in zip(predictions, truth):
        if predicted == actual:
            correct += 1
    return correct / len(predictions)
