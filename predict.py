"""
Prediction Module for Employee Attrition
- Reduced user input: `predict_minimal` accepts only a small set of essential fields and fills defaults for the rest.
- Multi-model support: user can choose which trained model to load (logistic, xgb, rf, svm, stacking, dt).

Usage examples at bottom show how to call:
    predictor = AttritionPredictor(model_name='logistic')
    result = predictor.predict_minimal({'Age': 30, 'MonthlyIncome':5000, 'YearsAtCompany':3, 'TotalWorkingYears':6, 'JobSatisfaction':3, 'OverTime':'No'})

Make sure to have model pickle files under `models/` like:
 - models/logistic_regression_model.pkl
 - models/xgboost_model.pkl
 - models/random_forest_model.pkl
 - models/svm_model.pkl
 - models/stacking_ensemble_model.pkl
 - models/decision_tree_model.pkl

Preprocessor file expected: models/preprocessor.pkl
Preprocessor may optionally include a 'defaults' dict with median/default values.
"""

import pandas as pd
import numpy as np
import pickle
import warnings
from typing import Dict, Any, Optional
warnings.filterwarnings('ignore')


class AttritionPredictor:
    MODEL_MAP = {
        'stacking': 'models/stacking_ensemble_model.pkl',
        'logistic': 'models/logistic_regression_model.pkl',
        'xgboost': 'models/xgboost_model.pkl',
        'rf': 'models/random_forest_model.pkl',
        'svm': 'models/svm_model.pkl',
        'dt': 'models/decision_tree_model.pkl'
    }

    # Minimal feature set we will accept from user in predict_minimal
    MINIMAL_FEATURES = ['Age', 'MonthlyIncome', 'YearsAtCompany', 'TotalWorkingYears',
                        'JobSatisfaction', 'EnvironmentSatisfaction', 'OverTime']

    def __init__(self, model_name: str = 'stacking',
                 model_path: Optional[str] = None,
                 preprocessor_path: str = 'models/preprocessor.pkl'):
        """Initialize predictor with selected model and preprocessor.

        model_name: choose from keys of MODEL_MAP (e.g., 'logistic', 'xgboost', 'stacking', ...)
        model_path: override model file path directly (optional)
        preprocessor_path: path to the pickled preprocessor metadata
        """
        # Resolve model path
        if model_path:
            self.model_path = model_path
        else:
            self.model_path = self.MODEL_MAP.get(model_name, self.MODEL_MAP['stacking'])
        self.model_name = model_name

        # Load model & preprocessor
        self.model = self.load_model(self.model_path)
        self.preprocessor_data = self.load_preprocessor(preprocessor_path)

        # Expect preprocessor_data to contain: label_encoders (dict), scaler, feature_names (list)
        self.label_encoders = self.preprocessor_data.get('label_encoders', {})
        self.scaler = self.preprocessor_data.get('scaler', None)
        self.feature_names = self.preprocessor_data.get('feature_names', [])

        # Defaults: prefer preprocessor-provided median/defaults for missing fields
        self.defaults = self.preprocessor_data.get('defaults', {
            'BusinessTravel': 'Travel_Rarely',
            'Department': 'Research & Development',
            'DistanceFromHome': 10,
            'Education': 3,
            'EducationField': 'Life Sciences',
            'Gender': 'Male',
            'JobInvolvement': 3,
            'JobRole': 'Research Scientist',
            'MaritalStatus': 'Single',
            'NumCompaniesWorked': 1,
            'OverTime': 'No',
            'PercentSalaryHike': 15,
            'PerformanceRating': 3,
            'TrainingTimesLastYear': 2,
            'WorkLifeBalance': 3,
            'YearsSinceLastPromotion': 1,
            'YearsWithCurrManager': 2,
            'DailyRate': 800
        })

        print(f"✓ Model loaded from {self.model_path} (model_name={self.model_name})")
        print(f"✓ Preprocessor loaded (features count={len(self.feature_names)})")

    def load_model(self, model_path: str):
        """Load trained model from pickle."""
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        return model

    def load_preprocessor(self, preprocessor_path: str):
        """Load preprocessor metadata and objects."""
        with open(preprocessor_path, 'rb') as f:
            preprocessor_data = pickle.load(f)
        return preprocessor_data

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived features - same logic as training.
        Safe to call even when some columns are missing; missing values remain NaN.
        """
        df = df.copy()
        # Use .get when columns may be missing
        df['PromotionGap'] = df.get('TotalWorkingYears', 0) - df.get('YearsSinceLastPromotion', 0)
        # avoid divide by zero
        df['LoyaltyIndex'] = df.get('YearsAtCompany', 0) / (df.get('Age', 0) + 1)
        df['SatisfactionLevel'] = (df.get('JobSatisfaction', 0) + df.get('EnvironmentSatisfaction', 0)) / 2
        df['TenureRatio'] = df.get('YearsAtCompany', 0) / (df.get('TotalWorkingYears', 0) + 1)
        df['IncomePerYear'] = df.get('MonthlyIncome', 0) / (df.get('TotalWorkingYears', 0) + 1)
        return df

    def _fill_defaults(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values using preprocessor defaults or simple heuristics."""
        df = df.copy()
        for k, v in self.defaults.items():
            if k not in df.columns:
                df[k] = v
            else:
                df[k] = df[k].fillna(v)

        # For numeric features not present in defaults but in feature_names, fill 0
        for feature in self.feature_names:
            if feature not in df.columns:
                df[feature] = 0
            else:
                if pd.api.types.is_numeric_dtype(df[feature].dtype):
                    df[feature] = df[feature].fillna(0)
                else:
                    df[feature] = df[feature].fillna('')
        return df

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categoricals using saved label encoders. Handle unseen labels gracefully."""
        df = df.copy()
        for col, encoder in self.label_encoders.items():
            if col in df.columns and col != 'Attrition':
                try:
                    # sklearn LabelEncoder doesn't handle unseen categories; attempt transform
                    df[col] = encoder.transform(df[col].astype(str))
                except Exception:
                    # fallback: map known classes, unknown->-1
                    classes = getattr(encoder, 'classes_', None)
                    if classes is not None:
                        mapping = {c: i for i, c in enumerate(classes)}
                        df[col] = df[col].map(lambda x: mapping.get(str(x), -1))
                    else:
                        # if encoder not scikit-learn-like, leave as is
                        df[col] = df[col].astype(str)
        return df

    def preprocess_input(self, input_data: Any) -> pd.DataFrame:
        """Preprocess input data for prediction.

        Accepts a dict (single) or DataFrame (batch). Returns scaled DataFrame aligned to feature_names.
        """
        # Convert dict to DataFrame
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = input_data.copy()

        # If user provided only minimal features, fill the rest
        df = self._fill_defaults(df)

        # Create derived features
        df = self.create_features(df)

        # Encode categoricals
        df = self._encode_categoricals(df)

        # Ensure all features present and in right order
        for feature in self.feature_names:
            if feature not in df.columns:
                df[feature] = 0

        df = df[self.feature_names]

        # Scale if scaler available
        if self.scaler is not None:
            try:
                df_scaled = pd.DataFrame(self.scaler.transform(df), columns=df.columns, index=df.index)
            except Exception:
                # If scaler can't transform (shape mismatch), skip scaling but warn
                print("⚠️ Warning: scaler transform failed — returning unscaled features")
                df_scaled = df
        else:
            df_scaled = df

        return df_scaled

    def _get_risk_level(self, leave_probability: float) -> str:
        if leave_probability < 0.3:
            return 'Low Risk'
        elif leave_probability < 0.6:
            return 'Medium Risk'
        else:
            return 'High Risk'

    # Public predict that expects full/complete input (keeps backwards compatibility)
    def predict(self, input_data: Any) -> Dict[str, Any]:
        X = self.preprocess_input(input_data)
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]
        result = {
            'prediction': 'Leave' if prediction == 1 else 'Stay',
            'prediction_code': int(prediction),
            'probability_stay': float(probability[0]),
            'probability_leave': float(probability[1]),
            'risk_level': self._get_risk_level(probability[1])
        }
        return result

    # New helper for reduced-input predictions
    def predict_minimal(self, minimal_input: Dict[str, Any]) -> Dict[str, Any]:
        """Allow user to provide a small set of features. The rest are filled from defaults.

        minimal_input should contain a subset of MINIMAL_FEATURES.
        """
        # Ensure minimal fields exist; fill missing minimal fields from defaults
        payload = {}
        for f in self.MINIMAL_FEATURES:
            if f in minimal_input:
                payload[f] = minimal_input[f]
            else:
                # pull from defaults or set a safe fallback
                payload[f] = self.defaults.get(f, 0)

        # Also ensure YearsAtCompany exists (used in derived features)
        if 'YearsAtCompany' not in payload:
            payload['YearsAtCompany'] = payload.get('YearsAtCompany', 0)

        return self.predict(payload)

    def predict_batch(self, input_df: pd.DataFrame) -> pd.DataFrame:
        X = self.preprocess_input(input_df)
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        results_df = input_df.copy()
        results_df['Predicted_Attrition'] = ['Leave' if p == 1 else 'Stay' for p in predictions]
        results_df['Probability_Leave'] = probabilities[:, 1]
        results_df['Risk_Level'] = [self._get_risk_level(p) for p in probabilities[:, 1]]
        return results_df

    def available_models(self) -> Dict[str, str]:
        """Return available model keys and resolved paths."""
        return self.MODEL_MAP

    def print_prediction(self, result: Dict[str, Any]):
        print("\n" + "="*60)
        print("ATTRITION PREDICTION RESULT")
        print("="*60)
        print(f"\n{'Prediction:':<25} {result['prediction']}")
        print(f"{'Probability to Stay:':<25} {result['probability_stay']:.2%}")
        print(f"{'Probability to Leave:':<25} {result['probability_leave']:.2%}")
        print(f"{'Risk Level:':<25} {result['risk_level']}")
        print("="*60)


# --------- Usage examples (run as script) ---------
if __name__ == '__main__':
    print("="*60)
    print("EMPLOYEE ATTRITION PREDICTION SYSTEM (MULTI-MODEL & MINIMAL INPUT)")
    print("="*60)

    # Show available models
    print('\nAvailable models:')
    for k, v in AttritionPredictor().available_models().items():
        print(f"  - {k}: {v}")

    # Example: Use logistic regression (recommended for recall)
    predictor_log = AttritionPredictor(model_name='logistic')
    minimal = {
        'Age': 35,
        'MonthlyIncome': 5000,
        'YearsAtCompany': 5,
        'TotalWorkingYears': 10,
        'JobSatisfaction': 4,
        'EnvironmentSatisfaction': 3,
        'OverTime': 'No'
    }
    res = predictor_log.predict_minimal(minimal)
    predictor_log.print_prediction(res)

    # Example: User chooses stacking ensemble explicitly
    predictor_stack = AttritionPredictor(model_name='stacking')
    res2 = predictor_stack.predict_minimal(minimal)
    predictor_stack.print_prediction(res2)

    # Batch example
    print('\n' + '='*60)
    employees_df = pd.DataFrame([minimal])
    print('Batch prediction using stacking:')
    print(predictor_stack.predict_batch(employees_df)[['Predicted_Attrition','Probability_Leave','Risk_Level']].to_string())

    print('\n' + '='*60)
    print('✓ Examples completed')
    print('='*60)
