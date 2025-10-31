"""
Model Explainability Module - Feature Importance and SHAP Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import pickle
import warnings
warnings.filterwarnings('ignore')


class ModelExplainer:
    def __init__(self, model, X_train, X_test, feature_names):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.feature_names = feature_names
        
    def plot_feature_importance(self, model_name='Model', top_n=15):
        """Plot feature importance for tree-based models"""
        print(f"\n{'='*60}")
        print(f"FEATURE IMPORTANCE - {model_name}")
        print("="*60)
        
        # Get feature importance
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            # For linear models
            importances = np.abs(self.model.coef_[0])
        else:
            print("Model doesn't support direct feature importance")
            return None
        
        # Create DataFrame
        feature_imp_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        # Print top features
        print(f"\nTop {top_n} Most Important Features:")
        print(feature_imp_df.head(top_n).to_string(index=False))
        
        # Plot
        plt.figure(figsize=(10, 8))
        top_features = feature_imp_df.head(top_n)
        
        sns.barplot(data=top_features, y='Feature', x='Importance', palette='viridis')
        plt.title(f'Top {top_n} Feature Importance - {model_name}', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score')
        plt.ylabel('Features')
        plt.tight_layout()
        
        plt.show()
        
        return feature_imp_df
    
    def shap_analysis(self, model_name='Model', sample_size=100):
        """Perform SHAP analysis for model interpretation"""
        print(f"\n{'='*60}")
        print(f"SHAP ANALYSIS - {model_name}")
        print("="*60)
        
        try:
            # Sample data for faster computation
            if len(self.X_test) > sample_size:
                X_sample = self.X_test.sample(n=sample_size, random_state=42)
            else:
                X_sample = self.X_test
            
            print(f"\nComputing SHAP values for {len(X_sample)} samples...")
            
            # Create SHAP explainer
            if hasattr(self.model, 'predict_proba'):
                # Tree-based models
                explainer = shap.TreeExplainer(self.model)
                shap_values = explainer.shap_values(X_sample)
                
                # For binary classification, use positive class
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]
            else:
                # Use KernelExplainer for other models (slower)
                explainer = shap.KernelExplainer(
                    self.model.predict_proba, 
                    shap.sample(self.X_train, 100)
                )
                shap_values = explainer.shap_values(X_sample)
                
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]
            
            print("✓ SHAP values computed")
            
            # Summary plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_sample, 
                            feature_names=self.feature_names,
                            show=False, max_display=15)
            plt.title(f'SHAP Summary Plot - {model_name}', 
                     fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            plt.savefig(f'outputs/shap_summary_{model_name.lower().replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
            plt.show()
            
            # Feature importance based on SHAP
            shap_importance = np.abs(shap_values).mean(axis=0)
            shap_importance_df = pd.DataFrame({
                'Feature': self.feature_names,
                'SHAP_Importance': shap_importance
            }).sort_values('SHAP_Importance', ascending=False)
            
            print(f"\nTop 10 Features by SHAP Importance:")
            print(shap_importance_df.head(10).to_string(index=False))
            
            # Bar plot
            plt.figure(figsize=(10, 8))
            top_shap = shap_importance_df.head(15)
            sns.barplot(data=top_shap, y='Feature', x='SHAP_Importance', 
                       palette='coolwarm')
            plt.title(f'Top 15 Features by SHAP Importance - {model_name}', 
                     fontsize=14, fontweight='bold')
            plt.xlabel('Mean |SHAP Value|')
            plt.ylabel('Features')
            plt.tight_layout()
            plt.savefig(f'outputs/shap_bar_{model_name.lower().replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
            plt.show()
            
            return shap_values, shap_importance_df
            
        except Exception as e:
            print(f"Error in SHAP analysis: {e}")
            print("Falling back to feature importance...")
            return None, None
    
    def explain_prediction(self, sample_index=0):
        """Explain individual prediction"""
        print(f"\n{'='*60}")
        print("INDIVIDUAL PREDICTION EXPLANATION")
        print("="*60)
        
        sample = self.X_test.iloc[sample_index:sample_index+1]
        prediction = self.model.predict(sample)[0]
        prediction_proba = self.model.predict_proba(sample)[0]
        
        print(f"\nSample Index: {sample_index}")
        print(f"Predicted Class: {'Leave' if prediction == 1 else 'Stay'}")
        print(f"Prediction Probability: {prediction_proba[1]:.4f}")
        
        print("\nSample Features:")
        for feature, value in zip(self.feature_names, sample.values[0]):
            print(f"  {feature:30}: {value:.4f}")
        
        try:
            # SHAP waterfall plot for single prediction
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(sample)
            
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            
            plt.figure(figsize=(10, 8))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
                    data=sample.values[0],
                    feature_names=self.feature_names
                ),
                show=False
            )
            plt.tight_layout()
            plt.savefig('outputs/shap_waterfall_individual.png', 
                       dpi=300, bbox_inches='tight')
            plt.show()
            
        except Exception as e:
            print(f"Could not generate waterfall plot: {e}")


def analyze_model_explainability(model_path, preprocessor_path, X_test, model_name='Model'):
    """Main function to run complete explainability analysis"""
    print("\n" + "="*60)
    print("MODEL EXPLAINABILITY ANALYSIS")
    print("="*60)
    
    # Load model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Load preprocessor for feature names
    with open(preprocessor_path, 'rb') as f:
        preprocessor_data = pickle.load(f)
        feature_names = preprocessor_data['feature_names']
    
    # Create dummy X_train (not used in most analyses)
    X_train = X_test.sample(min(100, len(X_test)), random_state=42)
    
    # Initialize explainer
    explainer = ModelExplainer(model, X_train, X_test, feature_names)
    
    # Feature importance
    feature_imp_df = explainer.plot_feature_importance(model_name=model_name, top_n=15)
    
    # SHAP analysis
    shap_values, shap_importance_df = explainer.shap_analysis(model_name=model_name, sample_size=100)
    
    # Explain individual prediction
    explainer.explain_prediction(sample_index=0)
    
    print("\n" + "="*60)
    print("✓ Explainability analysis completed")
    print("="*60)
    
    return feature_imp_df, shap_importance_df


if __name__ == "__main__":
    # Load test data
    from preprocess import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data('C:\\Users\\rocky\\Desktop\\StayPredict\\Employee-Attrition-ML\\data\\WA_Fn-UseC_-HR-Employee-Attrition.csv')
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    
    # Analyze Random Forest
    print("\n🔍 Analyzing Random Forest Model...")
    analyze_model_explainability(
        model_path='models/random_forest_model.pkl',
        preprocessor_path='models/preprocessor.pkl',
        X_test=X_test,
        model_name='Random Forest'
    )
    
    # Analyze Stacking Ensemble
    print("\n🔍 Analyzing Stacking Ensemble Model...")
    analyze_model_explainability(
        model_path='models/stacking_ensemble_model.pkl',
        preprocessor_path='models/preprocessor.pkl',
        X_test=X_test,
        model_name='Stacking Ensemble'
    )