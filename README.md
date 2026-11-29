# College Queue Time Predictor
Install Python 3.11 or 3.12. Open this folder in VS Code and open Terminal > New Terminal.
macOS: `python3 -m venv .venv` then `source .venv/bin/activate`.
Windows: `py -m venv .venv` then `.venv\Scripts\activate.bat` in Command Prompt.
Run `python -m pip install -r requirements.txt`, `python generate_data.py`, `python train_model.py`, then `python -m streamlit run app.py`.
Open http://localhost:8501. Stop with Ctrl+C.
The bundled CSV is synthetic. To use real data, collect representative observations in the app, back up queue_data.csv, replace it with real_observations.csv (rename the copy), run train_model.py again and restart the app. Do not run generate_data.py after replacing the CSV. Use enough real observations across locations and times before training. No student names are needed.
