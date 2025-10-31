# Model training script
"""
Model Training and Evaluation Module
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, classification_report, 
                             confusion_matrix)
import pickle
import os
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        
    def initialize_models(self):
        """Initialize all ML models"""
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=42, max_iter=1000, class_weight='balanced'
            ),
            'Decision Tree': DecisionTreeClassifier(
                random_state=42, max_depth=10, min_samples_split=20, 
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=200, random_state=42, max_depth=15, 
                min_samples_split=10, class_weight='balanced', n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=200, random_state=42, max_depth=6, 
                learning_rate=0.1, scale_pos_weight=3, n_jobs=-1,
                eval_metric='logloss'
            ),
            'SVM': SVC(
                kernel='rbf', probability=True, random_state=42, 
                class_weight='balanced', C=1.0
            )
        }
        print("✓ Models initialized")
    
    def train_single_model(self, name, model, X_train, y_train):
        """Train a single model"""
        print(f"\nTraining {name}...", end=" ")
        model.fit(X_train, y_train)
        print("✓")
        return model
    
    def evaluate_model(self, name, model, X_test, y_test):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
        }
        
        self.results[name] = metrics
        return metrics
    
    def train_all_models(self, X_train, y_train, X_test, y_test):
        """Train and evaluate all base models"""
        print("\n" + "="*60)
        print("TRAINING BASE MODELS")
        print("="*60)
        
        self.initialize_models()
        
        for name, model in self.models.items():
            # Train
            self.models[name] = self.train_single_model(name, model, X_train, y_train)
            
            # Evaluate
            metrics = self.evaluate_model(name, self.models[name], X_test, y_test)
            
            print(f"{name:20} | Accuracy: {metrics['Accuracy']:.4f} | "
                  f"F1: {metrics['F1-Score']:.4f} | ROC-AUC: {metrics['ROC-AUC']:.4f}")
    
    def create_stacking_ensemble(self, X_train, y_train, X_test, y_test):
        """Create and train stacking ensemble"""
        print("\n" + "="*60)
        print("TRAINING STACKING ENSEMBLE")
        print("="*60)
        
        # Base estimators
        estimators = [
            ('rf', self.models['Random Forest']),
            ('xgb', self.models['XGBoost']),
            ('svm', self.models['SVM'])
        ]
        
        # Meta learner
        meta_learner = LogisticRegression(random_state=42, max_iter=1000)
        
        # Stacking classifier
        stacking_clf = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_learner,
            cv=5,
            n_jobs=-1
        )
        
        print("Training Stacking Classifier...", end=" ")
        stacking_clf.fit(X_train, y_train)
        print("✓")
        
        # Evaluate
        metrics = self.evaluate_model('Stacking Ensemble', stacking_clf, X_test, y_test)
        
        print(f"\nStacking Ensemble | Accuracy: {metrics['Accuracy']:.4f} | "
              f"F1: {metrics['F1-Score']:.4f} | ROC-AUC: {metrics['ROC-AUC']:.4f}")
        
        self.models['Stacking Ensemble'] = stacking_clf
        return stacking_clf
    
    def get_results_dataframe(self):
        """Return results as a DataFrame"""
        df_results = pd.DataFrame(self.results).T
        df_results = df_results.round(4)
        df_results = df_results.sort_values('ROC-AUC', ascending=False)
        return df_results
    
    def print_model_comparison(self):
        """Print comprehensive model comparison"""
        print("\n" + "="*80)
        print("MODEL COMPARISON TABLE")
        print("="*80)
        
        df_results = self.get_results_dataframe()
        print(df_results.to_string())
        
        # Best model
        best_model_name = df_results.index[0]
        best_roc_auc = df_results.iloc[0]['ROC-AUC']
        
        print("\n" + "="*80)
        print(f"🏆 BEST MODEL: {best_model_name} (ROC-AUC: {best_roc_auc:.4f})")
        print("="*80)
        
        self.best_model = self.models[best_model_name]
        return best_model_name
    
    def print_classification_report(self, X_test, y_test, model_name=None):
        """Print detailed classification report"""
        if model_name is None:
            model = self.best_model
            model_name = "Best Model"
        else:
            model = self.models[model_name]
        
        y_pred = model.predict(X_test)
        
        print(f"\n{'='*60}")
        print(f"CLASSIFICATION REPORT - {model_name}")
        print('='*60)
        print(classification_report(y_test, y_pred, 
                                   target_names=['Stay', 'Leave']))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"                Predicted")
        print(f"              Stay  Leave")
        print(f"Actual Stay   {cm[0][0]:4d}  {cm[0][1]:4d}")
        print(f"       Leave  {cm[1][0]:4d}  {cm[1][1]:4d}")
    
    def save_models(self, output_dir='models'):
        """Save all trained models"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n{'='*60}")
        print("SAVING MODELS")
        print('='*60)
        
        for name, model in self.models.items():
            # Create safe filename
            filename = name.lower().replace(' ', '_') + '_model.pkl'
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            
            print(f"✓ Saved: {filepath}")
        
        # Save results
        results_path = os.path.join(output_dir, 'model_results.pkl')
        with open(results_path, 'wb') as f:
            pickle.dump(self.results, f)
        
        print(f"✓ Saved: {results_path}")
    
    def load_model(self, model_path):
        """Load a trained model"""
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ Model loaded from {model_path}")
        return model


if __name__ == "__main__":
    # Import preprocessor
    from preprocess import DataPreprocessor
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data('C:\\Users\\rocky\\Desktop\\StayPredict\\Employee-Attrition-ML\\data\\WA_Fn-UseC_-HR-Employee-Attrition.csv')
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    preprocessor.save_preprocessor()
    
    # Train models
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Create ensemble
    trainer.create_stacking_ensemble(X_train, y_train, X_test, y_test)
    
    # Print comparison
    best_model_name = trainer.print_model_comparison()
    print(f"\nBest Model: {best_model_name}")
    
    # Classification report
    trainer.print_classification_report(X_test, y_test, 'Stacking Ensemble')
    
    # Save models
    trainer.save_models()
    
    print("\n" + "="*60)
    print("✓ Training completed successfully!")
    print("="*60)