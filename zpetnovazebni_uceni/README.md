# Zpětnovazební učení – Q-learning

Školní prezentace s živou ukázkou v Pythonu (Gymnasium CartPole).

**Živá prezentace: https://vojtecholcman.github.io/BUAI/zpetnovazebni_uceni/**

## Ovládání

| Klávesa | Akce |
|---|---|
| → / mezerník / klik vpravo | další slide |
| ← / klik vlevo | předchozí slide |
| F | celá obrazovka |
| N | poznámky řečníka přes slide |
| P | okno řečníka (poznámky + název dalšího slidu, synchronizované s hlavním oknem) |
| Home / End | první / poslední slide |

Adresa `…/#5` otevře rovnou 5. slide.

## Demo

```
pip install "gymnasium[classic-control]" numpy matplotlib
python cartpole_qlearning.py random   # nenaučený agent
python cartpole_qlearning.py train    # trénink (asi 10 s), uloží q_table.npy
python cartpole_qlearning.py play     # naučený agent
```

## Soubory

| Soubor | Co to je |
|---|---|
| `index.html` | celá prezentace včetně poznámek řečníka |
| `cartpole_qlearning.py` | program (Q-learning na úloze CartPole) |
| `q_table.npy` | natrénovaná Q-tabulka |
| `rewards.npy` | skóre jednotlivých epizod z tréninku |
| `prompt.txt` | zadání pro vytvoření prezentace (zpětně sepsané) |

Program je i na [gistu](https://gist.github.com/vojtecholcman/13db645c0e6d1cf6d37f842586e0b517).
