# MLOps Lab CIE 1

PayFlow transaction processing time prediction project for the MLOps lab test.

- GitHub ID: developwithritika
- Email: ritikaroy.ai23@bmsce.ac.in
- Experiment: payflow-processing-seconds
- Registered model: payflow-processing-seconds-predictor

## Run Order

```bash
python src/train.py
python src/api.py --write-result
python src/register_model.py
python src/promote_model.py
```

Start the FastAPI service:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 9000
```
