# PostureGuard
A Machine learning python app that is able to recognise whether the posture of the user is considered bad or good. 

## Run locally

The webcam and posture model run in the desktop app on your computer. Camera frames are not sent to a browser or online service.
The live preview uses a Tkinter canvas, with the status text rendered above the video as native desktop text.

Create an isolated environment and install the app dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-torch.txt
.\.venv\Scripts\python.exe app.py
```

By default, `app.py` selects the top-level deep-learning checkpoint with the highest saved validation accuracy. Use `--model models/posture.joblib` for the scikit-learn model or `--model rules` for the rule-based classifier.

## Combine training CSVs

Merge the curated posture data, collected samples, and processed Roboflow data:

```powershell
.\.venv\Scripts\python.exe .\merge_training_data.py
.\.venv\Scripts\python.exe .\train_deep_model.py --data-dir .\data\combined_training
```

Deep training stops after three consecutive epochs without improved validation accuracy and saves the best epoch's weights. Use `--patience` to change that wait.

The raw session CSVs overlap the curated `posture_clean.csv`; to use the raw sessions instead of that curated file, run:

```powershell
.\.venv\Scripts\python.exe .\merge_training_data.py --sources raw-sessions samples roboflow
```

References: 
https://universe.roboflow.com/posturecorrection/posture_correction_v4/dataset/1/download