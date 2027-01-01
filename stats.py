"""Elle yazılmış istatistik fonksiyonları (hazır mean/std/min/max kullanılmaz)."""


def clean(values):
    """Eksik değerleri (NaN) atar. NaN, kendisine eşit olmayan tek değerdir."""
    return [float(v) for v in values if v == v]


def ft_count(values):
    total = 0
    for _ in values:
        total += 1
    return total


def ft_mean(values):
    total = 0.0
    for v in values:
        total += v
    return total / ft_count(values)


def ft_std(values):
    """Örneklem standart sapması: n yerine (n - 1)'e bölünür."""
    n = ft_count(values)
    if n < 2:
        return float("nan")
    mean = ft_mean(values)
    total = 0.0
    for v in values:
        total += (v - mean) ** 2
    return (total / (n - 1)) ** 0.5


def ft_min(values):
    smallest = values[0]
    for v in values:
        if v < smallest:
            smallest = v
    return smallest


def ft_max(values):
    largest = values[0]
    for v in values:
        if v > largest:
            largest = v
    return largest


def ft_percentile(values, p):
    """p, 0 ile 1 arasındadır. Örneğin 0.25 ilk çeyreği verir."""
    ordered = sorted(values)
    k = (ft_count(ordered) - 1) * p
    low = int(k)
    fraction = k - low
    if fraction == 0:
        return ordered[low]
    return ordered[low] + (ordered[low + 1] - ordered[low]) * fraction
