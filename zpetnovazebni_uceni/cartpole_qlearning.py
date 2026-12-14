"""
Q-learning na úloze CartPole (balancování tyče na vozíku) – knihovna Gymnasium.

Použití (živá ukázka na prezentaci):
    python cartpole_qlearning.py random            # nenaučený agent – jedná náhodně
    python cartpole_qlearning.py train             # trénink + graf učení, uloží q_table.npy
    python cartpole_qlearning.py train --show-every 250   # během tréninku občas ukáže okno
    python cartpole_qlearning.py play              # naučený agent (načte q_table.npy)

Instalace:
    pip install "gymnasium[classic-control]" numpy matplotlib
"""

import argparse
import time

import gymnasium as gym
import numpy as np

# ---------------------------------------------------------------------------
# 1) Diskretizace stavu
#    CartPole vrací 4 spojitá čísla: [poloha vozíku, rychlost vozíku,
#    úhel tyče, úhlová rychlost tyče]. Q-tabulka potřebuje konečný počet
#    stavů, proto každé číslo rozdělíme do "přihrádek" (binů).
# ---------------------------------------------------------------------------
BINS = [
    np.linspace(-2.4, 2.4, 2),    # poloha vozíku      -> 3 přihrádky
    np.linspace(-2.0, 2.0, 2),    # rychlost vozíku    -> 3 přihrádky
    np.linspace(-0.21, 0.21, 5),  # úhel tyče (rad)    -> 6 přihrádek
    np.linspace(-2.0, 2.0, 5),    # úhlová rychlost    -> 6 přihrádek
]
STATE_SHAPE = tuple(len(b) + 1 for b in BINS)   # (3, 3, 6, 6) = 324 stavů
N_ACTIONS = 2                                    # 0 = tlač doleva, 1 = tlač doprava


def discretize(obs):
    """Spojitý stav -> index do Q-tabulky."""
    return tuple(int(np.digitize(x, b)) for x, b in zip(obs, BINS))


# ---------------------------------------------------------------------------
# 2) Hyperparametry
# ---------------------------------------------------------------------------
ALPHA = 0.1          # rychlost učení (jak moc věříme nové zkušenosti)
GAMMA = 0.99         # diskontní faktor (jak moc nám záleží na budoucnosti)
EPS_START = 1.0      # na začátku 100 % náhodných akcí (průzkum)
EPS_END = 0.01       # na konci 1 % náhodných akcí (využívání znalostí)
EPS_DECAY = 0.998    # po každé epizodě epsilon *= EPS_DECAY


def choose_action(Q, s, eps, env):
    """Epsilon-greedy: s pravděpodobností eps náhodně, jinak nejlepší známá akce."""
    if np.random.random() < eps:
        return env.action_space.sample()
    return int(np.argmax(Q[s]))


def run_episode(env, Q=None, render_delay=0.0):
    """Odehraje jednu epizodu bez učení. Q=None -> náhodný agent."""
    obs, _ = env.reset()
    total, done = 0, False
    while not done:
        if Q is None:
            a = env.action_space.sample()
        else:
            a = int(np.argmax(Q[discretize(obs)]))
        obs, r, terminated, truncated, _ = env.step(a)
        total += r
        done = terminated or truncated
        if render_delay:
            time.sleep(render_delay)
    return total


def train(episodes, show_every=0, seed=42, plot=True):
    np.random.seed(seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    eval_env = gym.make("CartPole-v1")
    eval_env.reset(seed=seed + 100)

    Q = np.zeros(STATE_SHAPE + (N_ACTIONS,))
    eps = EPS_START
    rewards = []
    best_score, best_Q, best_ep = -1.0, Q.copy(), 0
    t0 = time.time()

    for ep in range(1, episodes + 1):
        obs, _ = env.reset()
        s = discretize(obs)
        total, done = 0, False

        while not done:
            a = choose_action(Q, s, eps, env)
            obs, r, terminated, truncated, _ = env.step(a)
            s2 = discretize(obs)

            # ---- Jádro Q-learningu: Bellmanova aktualizace ----
            # Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
            target = r if terminated else r + GAMMA * np.max(Q[s2])
            Q[s + (a,)] += ALPHA * (target - Q[s + (a,)])

            s = s2
            total += r
            done = terminated or truncated

        eps = max(EPS_END, eps * EPS_DECAY)
        rewards.append(total)

        # Tabulkový Q-learning na CartPole umí "zapomínat" – proto si průběžně
        # ověřujeme naučenou strategii (bez náhody) a ukládáme tu nejlepší.
        if ep % 100 == 0:
            greedy = np.mean([run_episode(eval_env, Q) for _ in range(10)])
            if greedy > best_score:
                best_score, best_Q, best_ep = greedy, Q.copy(), ep
            avg = np.mean(rewards[-100:])
            print(f"epizoda {ep:5d} | průměr tréninku: {avg:6.1f} "
                  f"| test bez náhody: {greedy:6.1f} | epsilon: {eps:.3f} "
                  f"| {time.time() - t0:5.1f} s")

        if show_every and ep % show_every == 0:
            demo_env = gym.make("CartPole-v1", render_mode="human")
            score = run_episode(demo_env, Q)
            demo_env.close()
            print(f"   >>> ukázka po {ep} epizodách: vydržel {score:.0f} kroků")

    env.close()
    eval_env.close()
    np.save("q_table.npy", best_Q)
    np.save("rewards.npy", np.array(rewards))
    print(f"Hotovo. Nejlepší Q-tabulka (epizoda {best_ep}, test {best_score:.0f}/500) "
          f"uložena do q_table.npy")
    Q = best_Q

    if plot:
        import matplotlib.pyplot as plt
        r = np.array(rewards)
        avg = np.convolve(r, np.ones(100) / 100, mode="valid")
        plt.figure(figsize=(9, 4))
        plt.plot(r, alpha=0.25, label="skóre epizody")
        plt.plot(range(99, len(r)), avg, linewidth=2, label="klouzavý průměr (100)")
        plt.axhline(500, linestyle="--", color="gray", label="maximum (500)")
        plt.xlabel("epizoda")
        plt.ylabel("počet kroků, než tyč spadla")
        plt.title("Jak se agent učí")
        plt.legend()
        plt.tight_layout()
        plt.show()
    return Q, rewards


def main():
    p = argparse.ArgumentParser(description="Q-learning – CartPole")
    p.add_argument("mode", choices=["random", "train", "play"])
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--show-every", type=int, default=0,
                   help="během tréninku každých N epizod ukázat okno")
    p.add_argument("--runs", type=int, default=3, help="kolik epizod přehrát")
    args = p.parse_args()

    if args.mode == "train":
        train(args.episodes, show_every=args.show_every)
        return

    Q = None
    if args.mode == "play":
        Q = np.load("q_table.npy")

    env = gym.make("CartPole-v1", render_mode="human")
    for i in range(args.runs):
        score = run_episode(env, Q)
        who = "náhodný agent" if Q is None else "naučený agent"
        print(f"{who} – pokus {i + 1}: vydržel {score:.0f} kroků (max 500)")
    env.close()


if __name__ == "__main__":
    main()
