# PostureGuard

PostureGuard is a Python desktop app that uses a webcam to check whether a user's
posture looks good or bad. It can show a live preview, detect common posture
issues, and send on-screen alerts.

Your webcam frames stay on your computer. They are not sent to a browser or an
online service.

## 1. Set up the app

Open PowerShell in the project folder and run:

```powershell
# Create a separate Python environment for this project
py -m venv .venv

# Install the normal app packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Install PyTorch for the deep-learning models
.\.venv\Scripts\python.exe -m pip install torch torchvision
```

## 2. Start PostureGuard

```powershell
.\.venv\Scripts\python.exe app.py
```

The app uses the best saved deep-learning model by default.

To try another model:

```powershell
# Use the scikit-learn model
.\.venv\Scripts\python.exe app.py --model models/posture.joblib

# Use the simple rule-based classifier
.\.venv\Scripts\python.exe app.py --model rules
```

Useful options:

- `--camera 0`: choose a different camera number
- `--hold 10`: wait 10 seconds before the first posture alert
- `--repeat 45`: wait 45 seconds before repeating an alert
- `--no-preview`: run without the live video window

## 3. Train the scikit-learn model

To train a model using `data/posture_samples.csv`:

```powershell
.\.venv\Scripts\python.exe train_model.py
```

You can also give it another CSV file:

```powershell
.\.venv\Scripts\python.exe train_model.py path\to\your-data.csv
```

## 4. Train the deep-learning models

The deep-learning trainer reads CSV files from `data/data_gatherer/`:

```powershell
.\.venv\Scripts\python.exe train_deep_model.py --data-dir data\data_gatherer
```

The trainer will save the best model files in `models/`. Training stops early
after three rounds without improvement. To change this limit, use `--patience`:

```powershell
.\.venv\Scripts\python.exe train_deep_model.py --patience 5
```

## Training data

The project includes the following training data folders:

- `data/posture_samples.csv`: prepared sample data
- `data/data_gatherer/`: recorded posture sessions
- `data/posture_correction_v4_processed.csv`: processed Roboflow data
- `data/posture_correction_v4.v1i.folder/`: original Roboflow data files

Roboflow reference:
https://universe.roboflow.com/posturecorrection/posture_correction_v4/dataset/1/download