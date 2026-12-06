BUS 458 Streamlit project
Run these commands in Anaconda Prompt after navigating to this folder:
conda activate streamlit-dev
python -m pip install -r requirements.txt
python -m streamlit run app.py

For Streamlit Community Cloud, upload app.py, requirements.txt, my_model.pkl and scaler.pkl to a GitHub repository. The notebook is included for reference only; it is not needed for deployment. Select app.py as the entrypoint.
The app uses the notebook's logistic regression model, training-set StandardScaler and 0.15 threshold. It does not implement the separate decision-tree lender routing exercise.
