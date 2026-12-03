# Lecture 26: emulator-guided ABC and lazy ABC

Two interactive notebooks.

**`26-emulator-guided-abc.ipynb`**

**`26b-lazy-abc-sheep.ipynb`**

Motivation for the sheep ABC is [this paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7020826/) combined with things like this:

![Sheep being rescued from a ditch](sheep-in-ditch.gif)

Apologies if I'm slandering sheep.

## Install

You need Python 3.11 or later. From this folder:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```sh
.venv/bin/jupyter lab 26-emulator-guided-abc.ipynb
.venv/bin/jupyter lab 26b-lazy-abc-sheep.ipynb
```

## Files

| file | contents |
|---|---|
| `26-emulator-guided-abc.ipynb` | the emulator-guided ABC notebook |
| `app.py` | its two panels: `ProposalBuilder` (cheap draws → q) and `ExpensiveRun` (expensive runs from q) |
| `emulator.py` | the two cheap models (`EMULATORS`), the cheap draws (`Pilot`), the proposal with Gaussian or histogram kernel (`Proposal`), and the weighted expensive sampler (`EmulatorABC`) |
| `abcsmc.py` | an unchanged copy of Lecture 18's file; `CubicModel` (the simulator, the acceptance test and the exact finite-ε reference) is used from it |
| `26b-lazy-abc-sheep.ipynb` | the lazy-ABC sheep notebook |
| `lazysheep.py` | the movement model, the frozen observed outing (`OBS_FIXES`), the pilot / validation / reference batches, the regression tree and continuation rule (`Policy`), and the lazy sampler (`LazyABC`) |
| `sheepapp.py` | its widgets and plots: `SheepExplorer` (simulate outings at chosen β) and `SheepDemo` (lazy ABC); it imports only `lazysheep.py` |
