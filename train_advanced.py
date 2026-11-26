
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, roc_auc_score, accuracy_score, 
                             confusion_matrix, roc_curve, auc)


# --- Configuration & Styling ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

sns.set_theme(style="whitegrid")

class ParkinsonsResearchPipeline:
    """
    A professional pipeline for Parkinson's Disease detection using 
    multi-model ensemble stacking.
    """
    
    def __init__(self, url):
        
        self.url = url       
        self.df = None
        self.scaler = MinMaxScaler((-1, 1))
        self.smote = SMOTE(random_state=42)
        self.stacking_model = None
        
    def load_data(self):
        
        logging.info("Step 1: Ingesting data from UCI Repository...")
        self.df = pd.read_csv(self.url)
        self.df.drop(['name'], axis=1, inplace=True)
        self.df['status'] = self.df['status'].astype('uint8')
        
        # Visualize Feature Correlations
        plt.figure(figsize=(12, 8))
        sns.heatmap(self.df.corr(), annot=False, cmap='coolwarm')
        plt.title("Exploratory Data Analysis: Feature Correlation Matrix")
        plt.show()

    def prepare_data(self):
        
        logging.info("Step 2: Performing Stratified Split and SMOTE Resampling...")
        X = self.df.drop(['status'], axis=1)
        y = self.df['status']
        
        # Stratified Split
        X_train, X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        
        # Scaling & Resampling
        self.X_train_res, self.y_train_res = self.smote.fit_resample(
            self.scaler.fit_transform(X_train), self.y_train
        )
        self.X_test_scaled = self.scaler.transform(X_test)
        self.feature_names = X.columns.tolist()

    def benchmark_base_models(self):
        
        logging.info("Step 3: Benchmarking Base Estimators...")
        self.algos = {
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "SVM": SVC(probability=True, random_state=42),
            "Naive Bayes": GaussianNB(),
            "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        }
        
        results = []
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for name, model in self.algos.items():
            
            scores = cross_val_score(model, self.X_train_res, self.y_train_res, cv=cv, scoring='accuracy')
            results.append({"Model": name, "Accuracy": scores.mean()})
            
        # Plot Model Comparison
        res_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
        plt.figure(figsize=(10, 5))
        sns.barplot(x="Accuracy", y="Model", data=res_df, palette="viridis")
        plt.title("Base Algorithm Performance (Cross-Validation)")
        plt.xlim(0.7, 1.0)
        plt.show()

    def train_stacking_ensemble(self):
        
        logging.info("Step 4: Training Advanced Stacking Meta-Learner...")
        # Use base models as Level-1 (excluding the intended Meta-Learner)
        estimators = [(name, model) for name, model in self.algos.items() if name != "Logistic Regression"]
        
        self.stacking_model = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(),
            cv=5,
            passthrough=True
        )
        self.stacking_model.fit(self.X_train_res, self.y_train_res)

    def evaluate_and_visualize(self):
        
        logging.info("Step 5: Final Evaluation on Hold-out Test Set...")
        y_pred = self.stacking_model.predict(self.X_test_scaled)
        y_prob = self.stacking_model.predict_proba(self.X_test_scaled)[:, 1]
        
        # 1. Confusion Matrix
        plt.figure(figsize=(6, 5))
        sns.heatmap(confusion_matrix(self.y_test, y_pred), annot=True, fmt='d', cmap='Greens')
        plt.title('Final Model Confusion Matrix')
        plt.ylabel('True Diagnosis')
        plt.xlabel('Predicted Diagnosis')
        plt.show()

        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(self.y_test, y_prob)
        plt.figure(figsize=(7, 7))
        plt.plot(fpr, tpr, label=f'Ensemble (AUC = {auc(fpr, tpr):.3f})', lw=2)
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend()
        plt.show()

        print("\n" + "="*40)
        print("COLLECTIVE PROJECT PERFORMANCE REPORT")
        print("="*40)
        print(classification_report(self.y_test, y_pred))

    def export_assets(self):
        
        joblib.dump(self.stacking_model, "stacking_ensemble.pkl")
        joblib.dump(self.scaler, "advanced_scaler.pkl")
        joblib.dump(self.feature_names, "feature_names.pkl")
        logging.info("All pipeline artifacts exported successfully.")
        
    def calculate_performance_metrics(self):
        
        logging.info("Step 6: Calculating Detailed Performance Metrics...")
        
        # Get predictions
        y_pred = self.stacking_model.predict(self.X_test_scaled)
        
        # Calculate individual components of the confusion matrix
        tn, fp, fn, tp = confusion_matrix(self.y_test, y_pred).ravel()
        
        # Calculate Metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        sensitivity = tp / (tp + fn)  # Also known as Recall
        specificity = tn / (tn + fp)
        
        print("\n" + "="*40)
        print("DETAILED ACCURACY REPORT")
        print("="*40)
        print(f"Overall Accuracy:  {accuracy:.2%}")
        print(f"Sensitivity:       {sensitivity:.2%} (Ability to detect Parkinson's)")
        print(f"Specificity:       {specificity:.2%} (Ability to detect Healthy)")
        print(f"Total Test Samples: {len(self.y_test)}")
        print("="*40)
# --- Execution Entry Point ---

if __name__ == "__main__":
    URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data'
    
    pipeline = ParkinsonsResearchPipeline(URL)
    pipeline.load_data()
    pipeline.prepare_data()
    pipeline.benchmark_base_models()
    pipeline.train_stacking_ensemble()
    pipeline.evaluate_and_visualize()
    pipeline.export_assets()
    pipeline.calculate_performance_metrics()