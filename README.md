# terminal 1: API
uvicorn app.api:app --reload --host 0.0.0.0 --port 8000

# terminal 2: UI
python -m app.ui
