# Multi-Armed Bandits in Reinforcement Learning

This project explores the **exploration–exploitation tradeoff** using Multi-Armed Bandit algorithms, a foundational concept in reinforcement learning. The goal is to evaluate strategies that balance trying new actions versus exploiting known rewards.

## Methods
- Implemented algorithms:
  - ε-Greedy
  - Upper Confidence Bound (UCB)
  - Thompson Sampling
- Simulated environments with stationary and non-stationary reward distributions.
- Compared cumulative rewards and regret across approaches.

## Results
- Thompson Sampling consistently achieved the best performance across environments.
- UCB outperformed ε-Greedy in most settings, especially with higher uncertainty.
- Visualizations show the convergence of strategies and tradeoffs over time.

## Repository Structure
- `notebooks/`: Jupyter notebooks with experiments
- `src/`: Core implementations of algorithms
- `results/`: Plots of rewards, regret, and comparisons
- `README.md`: Project documentation

## Keywords
Reinforcement Learning, Multi-Armed Bandits, Thompson Sampling, Exploration vs Exploitation

