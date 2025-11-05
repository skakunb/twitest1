# Twitter Sentiment RoBERTa Classifier

This project fine-tunes a RoBERTa model on the "Twitter Entity Sentiment Analysis" dataset
and serves it via FastAPI for single or batch predictions.

## Usage

1. **Download Dataset**
   ```python
   import kagglehub
   path = kagglehub.dataset_download("jp797498e/twitter-entity-sentiment-analysis")
   ```

2. **Preprocess and Train**
   ```bash
   bash run_train.sh
   ```

3. **Evaluate**
   ```bash
   bash run_eval.sh
   ```

4. **Serve Model**
   ```bash
   uvicorn src.api:app --host 0.0.0.0 --port 8000
   ```

5. **Test API**
   ```bash
   python -m tests.test_api
   ```
