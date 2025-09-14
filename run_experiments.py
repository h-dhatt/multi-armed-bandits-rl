import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from bandits import BernoulliBandit, EpsilonGreedy, UCB1, ThompsonSampling

def run(alg, bandit, T=5000):
    rewards = np.zeros(T)
    regret = np.zeros(T)
    best = np.max(bandit.probs)
    for t in range(T):
        a = alg.select()
        r = bandit.pull(a)
        alg.update(a, r)
        rewards[t] = r
        regret[t] = best - bandit.probs[a]
    return rewards.cumsum(), regret.cumsum()

if __name__ == '__main__':
    probs = [0.1, 0.2, 0.25, 0.15, 0.23]
    bandit = BernoulliBandit(probs, seed=1)
    algs = {
        'eps-greedy(0.1)': EpsilonGreedy(len(probs), 0.1, seed=1),
        'UCB1': UCB1(len(probs)),
        'Thompson': ThompsonSampling(len(probs), seed=1),
    }

    out = Path(__file__).resolve().parents[1] / 'outputs'
    out.mkdir(exist_ok=True)

    T = 3000
    plt.figure()
    for name, alg in algs.items():
        cumr, cumreg = run(alg, bandit, T=T)
        plt.plot(cumr, label=name)
    plt.title('Cumulative Reward'); plt.xlabel('T'); plt.ylabel('Reward')
    plt.legend(); plt.tight_layout()
    plt.savefig(out/'cumulative_reward.png', dpi=150)

    plt.figure()
    for name, alg in algs.items():
        # rerun to reset alg states
        alg = {'eps-greedy(0.1)': EpsilonGreedy(len(probs), 0.1, seed=1),
               'UCB1': UCB1(len(probs)),
               'Thompson': ThompsonSampling(len(probs), seed=1)}[name]
        _, cumreg = run(alg, bandit, T=T)
        plt.plot(cumreg, label=name)
    plt.title('Cumulative Regret'); plt.xlabel('T'); plt.ylabel('Regret')
    plt.legend(); plt.tight_layout()
    plt.savefig(out/'cumulative_regret.png', dpi=150)

    print('Saved bandit figures in outputs/.')