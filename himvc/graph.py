class GraphState:
    def __init__(self, omega, blocks, degree, embedding, response):
        self.omega = omega
        self.blocks = blocks
        self.degree = degree
        self.embedding = embedding
        self.response = response


class GraphOperator:
    def __init__(self, xp, n, block_size, block_threshold):
        self.xp = xp
        self.n = n
        self.size = n if n <= block_threshold else block_size
        self.cached = self.size >= n

    def _spans(self):
        return [(a, min(a + self.size, self.n)) for a in range(0, self.n, self.size)]

    def distances(self, Z, a, b):
        norms = self.xp.sum(Z * Z, axis=0)
        return self.xp.clip_min(norms[a:b, None] + norms[None, :] - 2 * (Z[:, a:b].T @ Z), 0.0)

    def _weights(self, Z, h2, a, b):
        W = self.xp.exp(self.distances(Z, a, b) / (-2 * h2))
        W[self.xp.arange(0, b - a), self.xp.arange(a, b)] = 0.0
        return W

    def blocks(self, Z, h2):
        if self.cached:
            W = self._weights(Z, h2, 0, self.n)
            return lambda: iter([(0, self.n, W)])
        return lambda: ((a, b, self._weights(Z, h2, a, b)) for a, b in self._spans())

    def median_distance(self, Z):
        xp, n = self.xp, self.n
        total = n * (n - 1) // 2
        norms = xp.sum(Z * Z, axis=0)
        low, high = 0.0, 4 * float(norms.max())

        def count(threshold):
            hits = 0
            for a, b in self._spans():
                hits += int(xp.sum(self.distances(Z, a, b) <= threshold))
            return (hits - n) // 2

        for _ in range(45):
            middle = 0.5 * (low + high)
            if count(middle) >= (total + 1) // 2:
                high = middle
            else:
                low = middle
            if high - low <= 1e-10 * high:
                break
        return high

    def evaluate(self, Z, h2, F):
        xp = self.xp
        blocks = self.blocks(Z, h2)
        degree = xp.concat([xp.sum(W, axis=1) for _, _, W in blocks()])
        degree = xp.clip_min(degree, 1e-300 if "64" in str(degree.dtype) else 1e-30)
        U = F / xp.sqrt(degree)[:, None]
        T = xp.concat([W @ U for _, _, W in blocks()])
        response = xp.sum(U * T, axis=1)
        return GraphState(F.shape[1] - float(xp.sum(response)), blocks, degree, U, response)

    def gradient(self, Z, h2, state):
        xp, U = self.xp, state.embedding
        q = state.response / state.degree
        Zt = Z.T
        qZt = q[:, None] * Zt
        rows, products = [], []
        for a, b, W in state.blocks():
            rows.append(0.5 * (W @ q - state.response[a:b]))
            coupled = 0.5 * (q[a:b, None] * (W @ Zt) + W @ qZt)
            products.append(coupled - (W * (U[a:b] @ U.T)) @ Zt)
        laplacian_product = Z * xp.concat(rows)[None, :] - xp.concat(products).T
        return -2.0 / h2 * laplacian_product

    def similarity(self, views, h2s):
        states = []
        for Z, h2 in zip(views, h2s):
            blocks = self.blocks(Z, h2)
            degree = self.xp.concat([self.xp.sum(W, axis=1) for _, _, W in blocks()])
            states.append((blocks, 1.0 / self.xp.sqrt(degree)[:, None]))
        if self.cached:
            total = 0.0
            for blocks, scale in states:
                _, _, W = next(blocks())
                total = total + scale * W * scale.T
            return total, lambda X: total @ X

        def apply(X):
            out = 0.0
            for blocks, scale in states:
                scaled = scale * X
                out = out + scale * self.xp.concat([W @ scaled for _, _, W in blocks()])
            return out

        return None, apply
