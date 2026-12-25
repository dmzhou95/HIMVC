def _orthogonalize(xp, X, basis):
    for _ in range(2):
        for Q in basis:
            X = X - Q @ (Q.T @ X)
        X = xp.qr(X)
    return X


def block_lanczos(xp, apply, start, c, depth=4, tol=1e-6, max_restarts=60):
    X = xp.qr(start)
    width = X.shape[1]
    for _ in range(max_restarts):
        basis, images = [X], [apply(X)]
        for _ in range(depth - 1):
            basis.append(_orthogonalize(xp, images[-1], basis))
            images.append(apply(basis[-1]))
        B, AB = xp.concat(basis, axis=1), xp.concat(images, axis=1)
        H = B.T @ AB
        values, vectors = xp.eigh(0.5 * (H + H.T))
        top, V = values[-width:], vectors[:, -width:]
        X = B @ V
        residual = AB @ V[:, -c:] - X[:, -c:] * top[-c:]
        if float(xp.sqrt(xp.sum(residual ** 2, axis=0)).max()) < tol:
            break
    return X
