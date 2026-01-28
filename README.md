# S2L-RealTime

Sketch-to-Localization real-time image editing system.

## Structure
- configs/       : single source of truth
- data/          : raw + synthetic datasets
- scripts/       : runnable pipeline stages
- src/           : core logic
- outputs/       : logs, figures, checkpoints

## Quick Start
```bash
bash setup_repo.sh
python scripts/1_generate_data.py
```
