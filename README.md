# Jogo da Vida de Conway — Análise Quantitativa (Entropia e Período)

Implementação instrumentada do Jogo da Vida de Conway (autômato celular 2D, regra B3/S23)
para a disciplina de Autômatos Celulares, com cálculo de densidade, entropia de Shannon
local e detecção automática de período.

## Uso
```bash
pip install numpy matplotlib
python3 game_of_life_analysis.py --pattern glider --size 40 --steps 200
```

Padrões disponíveis: `glider`, `blinker`, `random`, `gosper_glider_gun`.

## Conteúdo
- `game_of_life_analysis.py` — código-fonte
- `output_*/` — dados e figuras gerados para cada condição inicial testada
