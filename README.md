# Machine Learning Coursework: ID3 and MDP

This repository contains two Python modules:

- `ID3/`: An implementation of the ID3 decision tree algorithm with utilities and example experiments on a small CSV dataset.
- `MDP/`: Markov Decision Process utilities and reinforcement learning algorithms (value iteration, policy iteration, Monte Carlo) with a simple grid-world environment.

## Requirements

Python 3.9+ is recommended. Install dependencies from `requirements.txt`.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you are on macOS/Linux, activate with:

```bash
source .venv/bin/activate
```

## Project Structure

```
ID3/
  ID3.py
  DecisonTree.py
  ID3_experiments.py
  utils.py
  ID3-dataset/
    train.csv
    test.csv

MDP/
  mdp.py
  mdp_rl_implementation.py
  simulator.py
  main.py
  board
  terminal_states
  transition_function
```

## Usage

### ID3

Run the example experiment which trains an ID3 tree and prints accuracy:

```bash
cd ID3
python ID3_experiments.py
```

Notes:
- The dataset files are in `ID3/ID3-dataset/` and are loaded automatically by `utils.load_data_set('ID3')`.
- You can toggle formatted output using `utils.set_formatted_values(True)`.

### MDP

Run the MDP demo which showcases value iteration, policy evaluation/iteration, and a Monte Carlo example:

```bash
cd MDP
python main.py
```

The grid-world configuration files are:
- `board`: grid with numeric rewards and walls ("WALL")
- `terminal_states`: terminal coordinate pairs (row,col)
- `transition_function`: transition probabilities per intended action

`mdp.MDP.load_mdp()` reads these files and constructs the environment. The Monte Carlo example reads episodes from `simulator_results.txt`.

## Development Tips

- Set your personal `ID` in `ID3/utils.py` to ensure deterministic behavior for any randomized utilities.
- The ID3 implementation depends on Numpy/Pandas/Matplotlib/Scikit-learn utilities for data handling; ensure the requirements are installed.
- The MDP pretty-printing uses `termcolor` for colored terminal output.

## Testing

There is a basic `unit_test.py` in `ID3/`. You can run it with:

```bash
cd ID3
python unit_test.py
```

## License

Educational use. Add a proper license if distributing.


