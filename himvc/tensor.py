def shrink(xp, sigma, tau, p):
    if tau == 0:
        return sigma
    if p == 1:
        return xp.clip_min(sigma - tau, 0.0)
    floor = (tau * p * (1 - p)) ** (1 / (2 - p))
    exists = floor + tau * p * floor ** (p - 1) < sigma
    s = xp.clip_min(sigma, floor)
    for _ in range(30):
        value = s + tau * p * s ** (p - 1) - sigma
        slope = 1 - tau * p * (1 - p) * s ** (p - 2)
        s = xp.clip_min(s - value / xp.clip_min(slope, 1e-12), floor)
    better = tau * s ** p + 0.5 * (s - sigma) ** 2 < 0.5 * sigma ** 2
    return xp.where(exists & better, s, xp.zeros_like(s))


def slice_multiplicity(m):
    return [1 if i == 0 or 2 * i == m else 2 for i in range(m // 2 + 1)]


def schatten_power(xp, tensor, p):
    m = tensor.shape[0]
    spectrum = xp.rfft(tensor)
    total = 0.0
    for i, multiplicity in enumerate(slice_multiplicity(m)):
        total += multiplicity * float(xp.sum(xp.svdvals(spectrum[i]) ** p))
    return total


def schatten_prox(xp, tensor, tau, p):
    m = tensor.shape[0]
    spectrum = xp.rfft(tensor)
    slices, power = [], 0.0
    for i, multiplicity in enumerate(slice_multiplicity(m)):
        u, sigma, vh = xp.svd(spectrum[i])
        s = shrink(xp, sigma, tau, p)
        slices.append((u * s) @ vh)
        power += multiplicity * float(xp.sum(s ** p))
    return xp.irfft(xp.stack(slices), m), power
