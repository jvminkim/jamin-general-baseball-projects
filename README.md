# jamin-general-baseball-projects

Shared baseball code used across my projects.

| File | What it does |
| --- | --- |
| `helpers.py` | Reads Statcast data from a local Postgres database, and filters it by player |
| `ml_helpers.py` | Trains, tunes, evaluates and plots scikit-learn style models (XGBoost by default) |
| `plot_helpers.py` | Pitch movement plots |
| `testing_helpers.py` | Scores predictions against actual results |
| `example-plots/` | Example SHAP and partial dependence plots |
| `movement_example_skubal.png` | Example movement plot |

## Database password

`helpers()` reads the Postgres password from the `PGPASSWORD` environment variable. You can also pass it: `helpers(password="...")`.

Set it once on each computer, then restart the terminal and Positron:

```
# Mac
echo 'export PGPASSWORD="your-password"' >> ~/.zshrc

# Windows
setx PGPASSWORD "your-password"
```

If a notebook on the Mac still can't see it, pass the password to `helpers()` instead.

## Stuff models

These live in their own repos and are ignored here:

- `pitch_sim/`: [pitch-sim-replica](https://github.com/jvminkim/pitch-sim-replica)
- `pitchbot/`: [pitchbot-replica](https://github.com/jvminkim/pitchbot-replica)

To get the same layout on another computer, run these inside this folder:

```
git clone https://github.com/jvminkim/pitch-sim-replica.git pitch_sim
git clone https://github.com/jvminkim/pitchbot-replica.git pitchbot
```
