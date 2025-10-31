"""
Optimized Data Preprocessing Module for Employee Attrition Prediction
Key Improvements:
- Advanced feature engineering with domain knowledge
- Intelligent outlier handling
- Better categorical encoding strategies
- Feature selection based on importance
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = RobustScaler()  # More robust to outliers
        self.feature_names = None
        self.important_features = None
        
    def load_data(self, filepath):
        """Load the HR dataset"""
        df = pd.read_csv(filepath)
        print(f"Dataset loaded: {df.shape}")
        print(f"Missing values: {df.isnull().sum().sum()} total")
        print(f"Attrition rate: {(df['Attrition']=='Yes').sum()/len(df)*100:.2f}%")
        return df
    
    def create_features(self, df):
        """Create advanced derived features with domain knowledge"""
        df = df.copy()
        
        # === Career Progression Features ===
        df['PromotionGap'] = df['YearsSinceLastPromotion'] / (df['YearsAtCompany'] + 1)
        df['CareerStagnation'] = (df['YearsSinceLastPromotion'] > 3).astype(int)
        df['PromotionRate'] = df['YearsAtCompany'] / (df['YearsSinceLastPromotion'] + 1)
        
        # === Loyalty and Tenure Features ===
        df['LoyaltyIndex'] = df['YearsAtCompany'] / (df['TotalWorkingYears'] + 1)
        df['CompanyHopper'] = (df['NumCompaniesWorked'] > df['TotalWorkingYears'] / 3).astype(int)
        df['JobStability'] = df['YearsInCurrentRole'] / (df['YearsAtCompany'] + 1)
        df['ManagerStability'] = df['YearsWithCurrManager'] / (df['YearsAtCompany'] + 1)
        
        # === Satisfaction Features ===
        df['SatisfactionScore'] = (
            df['JobSatisfaction'] + 
            df['EnvironmentSatisfaction'] + 
            df['RelationshipSatisfaction']
        ) / 3
        df['LowSatisfaction'] = (df['SatisfactionScore'] < 2.5).astype(int)
        df['HighSatisfaction'] = (df['SatisfactionScore'] >= 3.5).astype(int)
        
        # === Compensation Features ===
        df['IncomePerYear'] = df['MonthlyIncome'] / (df['TotalWorkingYears'] + 1)
        df['IncomePerLevel'] = df['MonthlyIncome'] / (df['JobLevel'] + 1)
        df['SalaryGrowthRate'] = df['PercentSalaryHike'] / 100
        df['LowIncome'] = (df['MonthlyIncome'] < df['MonthlyIncome'].quantile(0.25)).astype(int)
        
        # === Work-Life Balance Features ===
        df['WorkLifeScore'] = df['WorkLifeBalance'] * (4 - df['JobInvolvement'])
        df['OverworkRisk'] = ((df['OverTime'] == 'Yes') & (df['WorkLifeBalance'] <= 2)).astype(int)
        df['TravelStress'] = df['BusinessTravel'].map({
            'Non-Travel': 0, 
            'Travel_Rarely': 1, 
            'Travel_Frequently': 2
        })
        
        # === Age and Experience Features ===
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 30, 40, 50, 100], labels=[0, 1, 2, 3])
        df['ExperienceLevel'] = pd.cut(df['TotalWorkingYears'], 
                                       bins=[0, 5, 10, 20, 50], 
                                       labels=[0, 1, 2, 3])
        df['EarlyCareer'] = (df['TotalWorkingYears'] < 5).astype(int)
        df['MidCareer'] = ((df['TotalWorkingYears'] >= 5) & (df['TotalWorkingYears'] < 15)).astype(int)
        
        # === Performance and Growth Features ===
        df['HighPerformer'] = (df['PerformanceRating'] >= 4).astype(int)
        df['TrainingInvestment'] = df['TrainingTimesLastYear'] * df['YearsAtCompany']
        df['StockOptionValue'] = df['StockOptionLevel'] * df['MonthlyIncome']
        
        # === Risk Indicators ===
        df['AttritionRiskScore'] = (
            (df['OverTime'] == 'Yes').astype(int) * 2 +
            (df['JobSatisfaction'] <= 2).astype(int) * 2 +
            (df['EnvironmentSatisfaction'] <= 2).astype(int) +
            (df['WorkLifeBalance'] <= 2).astype(int) +
            (df['YearsSinceLastPromotion'] > 3).astype(int) * 2 +
            (df['NumCompaniesWorked'] > 3).astype(int)
        )
        
        # === Interaction Features ===
        df['IncomeDistanceInteraction'] = df['MonthlyIncome'] / (df['DistanceFromHome'] + 1)
        df['SatisfactionInvolvementInteraction'] = df['JobSatisfaction'] * df['JobInvolvement']
        df['AgeTenureRatio'] = df['Age'] / (df['TotalWorkingYears'] + 1)
        
        print("✓ Advanced feature engineering completed")
        return df
    
    def drop_irrelevant_features(self, df):
        """Drop columns that don't contribute to prediction"""
        cols_to_drop = []
        
        # Known irrelevant columns
        potential_drops = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber']
        for col in potential_drops:
            if col in df.columns:
                cols_to_drop.append(col)
        
        # Drop constant columns
        for col in df.columns:
            if col != 'Attrition' and df[col].nunique() <= 1:
                cols_to_drop.append(col)
        
        cols_to_drop = list(set(cols_to_drop))
        
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            print(f"✓ Dropped {len(cols_to_drop)} columns: {cols_to_drop}")
        
        return df
    
    def encode_categorical(self, df, target_col='Attrition', fit=True):
        """Encode categorical variables with optimized strategies"""
        df = df.copy()
        
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if target_col in categorical_cols:
            categorical_cols.remove(target_col)
        
        # Encode target variable
        if target_col in df.columns:
            if fit:
                self.label_encoders[target_col] = LabelEncoder()
                df[target_col] = self.label_encoders[target_col].fit_transform(df[target_col])
            else:
                df[target_col] = self.label_encoders[target_col].transform(df[target_col])
        
        # Encode other categorical variables
        for col in categorical_cols:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                try:
                    df[col] = self.label_encoders[col].transform(df[col].astype(str))
                except ValueError:
                    # Handle unseen categories
                    df[col] = df[col].map(
                        dict(zip(self.label_encoders[col].classes_, 
                                self.label_encoders[col].transform(self.label_encoders[col].classes_)))
                    ).fillna(-1)
        
        print(f"✓ Encoded {len(categorical_cols)} categorical features")
        return df
    
    def handle_outliers(self, X, method='clip'):
        """Handle outliers using IQR method"""
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = X[col].quantile(0.25)
            Q3 = X[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            
            if method == 'clip':
                X[col] = X[col].clip(lower_bound, upper_bound)
        
        return X
    
    def select_features(self, X, y, threshold=0.01):
        """Select important features using Random Forest"""
        print("\n✓ Performing feature selection...")
        
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Select features above threshold
        important_features = feature_importance[
            feature_importance['importance'] >= threshold
        ]['feature'].tolist()
        
        self.important_features = important_features
        
        print(f"✓ Selected {len(important_features)} features out of {len(X.columns)}")
        print(f"\nTop 10 Most Important Features:")
        for idx, row in feature_importance.head(10).iterrows():
            print(f"  {row['feature']:30s}: {row['importance']:.4f}")
        
        return X[important_features]
    
    def scale_features(self, X, fit=True):
        """Scale numerical features using RobustScaler"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        print("✓ Features scaled with RobustScaler")
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    def prepare_data(self, df, target_col='Attrition', test_size=0.2, 
                     random_state=42, feature_selection=True):
        """Complete optimized preprocessing pipeline"""
        print("\n" + "="*60)
        print("OPTIMIZED PREPROCESSING PIPELINE")
        print("="*60)
        
        # Feature engineering
        df = self.create_features(df)
        
        # Drop irrelevant features
        df = self.drop_irrelevant_features(df)
        
        # Encode categorical variables
        df = self.encode_categorical(df, target_col, fit=True)
        
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Handle outliers
        X = self.handle_outliers(X)
        
        # Split data first
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\n✓ Train set: {X_train.shape}, Test set: {X_test.shape}")
        print(f"✓ Class distribution - Train: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")
        
        # Feature selection on training data only
        if feature_selection:
            X_train = self.select_features(X_train, y_train)
            X_test = X_test[self.important_features]
        else:
            self.feature_names = X_train.columns.tolist()
        
        # Scale features
        X_train = self.scale_features(X_train, fit=True)
        X_test = self.scale_features(X_test, fit=False)
        
        self.feature_names = X_train.columns.tolist()
        
        return X_train, X_test, y_train, y_test
    
    def save_preprocessor(self, filepath='models/preprocessor.pkl'):
        """Save preprocessor objects"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        preprocessor_data = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'important_features': self.important_features
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(preprocessor_data, f)
        
        print(f"\n✓ Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath='models/preprocessor.pkl'):
        """Load preprocessor objects"""
        with open(filepath, 'rb') as f:
            preprocessor_data = pickle.load(f)
        
        self.label_encoders = preprocessor_data['label_encoders']
        self.scaler = preprocessor_data['scaler']
        self.feature_names = preprocessor_data['feature_names']
        self.important_features = preprocessor_data.get('important_features', None)
        
        print(f"✓ Preprocessor loaded from {filepath}")


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    
    # Load data
    df = preprocessor.load_data('data/WA_Fn-UseC_-HR-Employee-Attrition.csv')
    
    # Prepare data
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df, feature_selection=True)
    
    # Save preprocessor
    preprocessor.save_preprocessor()
    
    print("\n" + "="*60)
    print("✓ Optimized preprocessing completed successfully!")
    print("="*60)