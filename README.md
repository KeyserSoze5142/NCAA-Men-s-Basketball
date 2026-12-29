# CBB Model

NCAA Division I men's basketball ratings and game predictions.

- `docs/` is the website (GitHub Pages). `docs/data.json` is rebuilt by the updater.
- `model/` is the model. `update.sh` pulls the latest ESPN box scores (sportsdataverse `hoopR-mbb-data`), refits the ratings and writes new predictions.
- `.github/workflows/update.yml` runs the update twice a day and commits the new data. It can also be run by hand from the Actions tab.

Set up for the 2026-27 season (`2027` in the model files).
