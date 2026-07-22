"""
game_of_life_analysis.py

Implementacao do Jogo da Vida de Conway (autômato celular 2D, binário,
vizinhança de Moore, regra B3/S23) com instrumentação para análise
quantitativa de padrões emergentes.

Métricas calculadas a cada geração:
  - Densidade de células vivas (rho)
  - Entropia de Shannon local (janela 3x3), como proxy de "complexidade"
  - Detecção de ciclo (período) via hashing de estados
  - Classificação assintótica do padrão: extinção, estático, oscilante,
    ou não convergente dentro do horizonte de simulação

Uso:
    python3 game_of_life_analysis.py --pattern glider --size 40 --steps 200
    python3 game_of_life_analysis.py --pattern random --size 60 --steps 300 --density 0.35

Saída:
    - results.csv           (série temporal de densidade e entropia)
    - summary.json          (classificação final, período detectado, etc.)
    - frames/frame_XXXX.png (opcional, com --save-frames)

Autor: [SEU NOME]
Disciplina: Autômatos Celulares
Repositório: https://github.com/SEU_USUARIO/cellular-automata-game-of-life
"""

import argparse
import csv
import hashlib
import json
import os

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# --------------------------------------------------------------------------
# Núcleo do autômato
# --------------------------------------------------------------------------

def step(grid: np.ndarray) -> np.ndarray:
    """Aplica uma iteração da regra B3/S23 (Jogo da Vida) com contorno toroidal."""
    neighbor_count = sum(
        np.roll(np.roll(grid, dy, axis=0), dx, axis=1)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if not (dy == 0 and dx == 0)
    )
    birth = (neighbor_count == 3) & (grid == 0)
    survive = ((neighbor_count == 2) | (neighbor_count == 3)) & (grid == 1)
    return (birth | survive).astype(np.uint8)


def local_shannon_entropy(grid: np.ndarray, window: int = 3) -> float:
    """
    Estima a entropia de Shannon média sobre janelas locais de tamanho
    `window` x `window`, usada como proxy de complexidade espacial
    (Wolfram, 1984; Langton, 1990). Grade binária -> 2^9 configurações
    possíveis por janela 3x3.
    """
    h, w = grid.shape
    pad = window // 2
    padded = np.pad(grid, pad, mode="wrap")
    configs = {}
    for i in range(h):
        for j in range(w):
            patch = padded[i:i + window, j:j + window].tobytes()
            configs[patch] = configs.get(patch, 0) + 1
    total = h * w
    probs = np.array(list(configs.values())) / total
    entropy = -np.sum(probs * np.log2(probs))
    return float(entropy)


def state_hash(grid: np.ndarray) -> str:
    return hashlib.sha1(grid.tobytes()).hexdigest()


# --------------------------------------------------------------------------
# Padrões iniciais
# --------------------------------------------------------------------------

def make_pattern(name: str, size: int, density: float = 0.3, seed: int = 42) -> np.ndarray:
    grid = np.zeros((size, size), dtype=np.uint8)
    rng = np.random.default_rng(seed)

    if name == "random":
        grid = (rng.random((size, size)) < density).astype(np.uint8)

    elif name == "glider":
        glider = np.array([[0, 1, 0],
                            [0, 0, 1],
                            [1, 1, 1]], dtype=np.uint8)
        grid[1:4, 1:4] = glider

    elif name == "blinker":
        c = size // 2
        grid[c, c - 1:c + 2] = 1

    elif name == "gosper_glider_gun":
        gun = [
            (5, 1), (5, 2), (6, 1), (6, 2),
            (5, 11), (6, 11), (7, 11), (4, 12), (8, 12),
            (3, 13), (9, 13), (3, 14), (9, 14), (6, 15),
            (4, 16), (8, 16), (5, 17), (6, 17), (7, 17), (6, 18),
            (3, 21), (4, 21), (5, 21), (3, 22), (4, 22), (5, 22),
            (2, 23), (6, 23), (1, 25), (2, 25), (6, 25), (7, 25),
            (3, 35), (4, 35), (3, 36), (4, 36),
        ]
        for (r, c) in gun:
            if r < size and c < size:
                grid[r, c] = 1
    else:
        raise ValueError(f"Padrão desconhecido: {name}")

    return grid


# --------------------------------------------------------------------------
# Loop principal de simulação
# --------------------------------------------------------------------------

def run(pattern: str, size: int, steps: int, density: float,
        save_frames: bool, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    frames_dir = os.path.join(outdir, "frames")
    if save_frames:
        os.makedirs(frames_dir, exist_ok=True)

    grid = make_pattern(pattern, size, density)

    seen_hashes = {}
    rows = []
    period_detected = None
    period_start = None

    for t in range(steps):
        rho = grid.sum() / grid.size
        h = local_shannon_entropy(grid)
        rows.append((t, rho, h))

        state_key = state_hash(grid)
        if state_key in seen_hashes and period_detected is None:
            period_detected = t - seen_hashes[state_key]
            period_start = seen_hashes[state_key]
        seen_hashes[state_key] = t

        if save_frames and HAS_MPL and t % max(1, steps // 40) == 0:
            plt.figure(figsize=(4, 4))
            plt.imshow(grid, cmap="binary")
            plt.axis("off")
            plt.title(f"t={t}")
            plt.savefig(os.path.join(frames_dir, f"frame_{t:04d}.png"),
                        dpi=110, bbox_inches="tight")
            plt.close()

        grid = step(grid)

    # classificação assintótica
    final_density = rows[-1][1]
    if final_density == 0:
        classification = "extinção"
    elif period_detected == 1:
        classification = "estático (natureza morta)"
    elif period_detected is not None and period_detected > 1:
        classification = f"oscilante (período={period_detected})"
    else:
        classification = "não convergente no horizonte simulado"

    with open(os.path.join(outdir, "results.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "densidade", "entropia_local"])
        writer.writerows(rows)

    summary = {
        "pattern": pattern,
        "size": size,
        "steps": steps,
        "classification": classification,
        "period_detected": period_detected,
        "period_start": period_start,
        "final_density": final_density,
        "max_entropy": max(r[2] for r in rows),
        "mean_entropy": float(np.mean([r[2] for r in rows])),
    }
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if HAS_MPL:
        ts = [r[0] for r in rows]
        rhos = [r[1] for r in rows]
        ents = [r[2] for r in rows]
        fig, ax1 = plt.subplots(figsize=(7, 4))
        ax1.plot(ts, rhos, color="tab:blue", label="Densidade")
        ax1.set_xlabel("Geração (t)")
        ax1.set_ylabel("Densidade de células vivas", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(ts, ents, color="tab:red", alpha=0.7, label="Entropia local")
        ax2.set_ylabel("Entropia de Shannon (janela 3x3)", color="tab:red")
        fig.suptitle(f"Dinâmica temporal — padrão inicial: {pattern}")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "dynamics.png"), dpi=150)
        plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jogo da Vida com análise quantitativa")
    parser.add_argument("--pattern", default="glider",
                         choices=["glider", "blinker", "random", "gosper_glider_gun"])
    parser.add_argument("--size", type=int, default=40)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--density", type=float, default=0.3)
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--outdir", default="output")
    args = parser.parse_args()

    run(args.pattern, args.size, args.steps, args.density,
        args.save_frames, args.outdir)
