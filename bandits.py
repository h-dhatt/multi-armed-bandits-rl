import numpy as np

class BernoulliBandit:
    def __init__(self, probs, seed=0):
        self.probs = np.array(probs)
        self.rng = np.random.default_rng(seed)

    def pull(self, arm):
        return 1 if self.rng.random() < self.probs[arm] else 0

class EpsilonGreedy:
    def __init__(self, n_arms, eps=0.1, seed=0):
        self.n = n_arms
        self.eps = eps
        self.counts = np.zeros(n_arms, dtype=int)
        self.values = np.zeros(n_arms)
        self.rng = np.random.default_rng(seed)

    def select(self):
        if self.rng.random() < self.eps:
            return self.rng.integers(0, self.n)
        return int(np.argmax(self.values))

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n

class UCB1:
    def __init__(self, n_arms):
        self.n = n_arms
        self.counts = np.zeros(n_arms, dtype=int)
        self.values = np.zeros(n_arms)
        self.t = 0

    def select(self):
        self.t += 1
        for a in range(self.n):
            if self.counts[a] == 0:
                return a
        ucb = self.values + np.sqrt(2*np.log(self.t) / self.counts)
        return int(np.argmax(ucb))

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n

class ThompsonSampling:
    def __init__(self, n_arms, seed=0):
        self.n = n_arms
        self.alpha = np.ones(n_arms)
        self.beta = np.ones(n_arms)
        self.rng = np.random.default_rng(seed)

    def select(self):
        samples = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, arm, reward):
        self.alpha[arm] += reward
        self.beta[arm] += (1 - reward)