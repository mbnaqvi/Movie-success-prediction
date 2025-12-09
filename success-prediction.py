import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Movie Success Prediction", layout="wide")

def custom_title(text):
    st.markdown(f"<h1 style='text-align: center; color: #000080; font-size: 3rem;'>{text}</h1>", unsafe_allow_html=True)

def custom_subheader(text):
    st.markdown(f"<h2 style='color: #006666; border-bottom: 2px solid #006666; padding-bottom: 10px;'>{text}</h2>", unsafe_allow_html=True)

custom_title("MOVIE SUCCESS PREDICTION AND BOX OFFICE REVENUE ANALYSIS")

@st.cache_data
def load_data():
    return pd.read_csv('movies_metadata.csv', low_memory=False)

try:
    df = load_data()
    st.write(f"\n{df.shape[0]} movies, {df.shape[1]} features")
    custom_subheader("DATA CLEANING AND PREPROCESSING")
    st.write("**Missing Values Before Cleaning:**")
    missing = df.isnull().sum()
    st.write(missing[missing > 0])

    if 'revenue' in df.columns:
        df['revenue'] = pd.to_numeric(df['revenue'], errors='coerce')
    if 'budget' in df.columns:
        df['budget'] = pd.to_numeric(df['budget'], errors='coerce')
    if 'runtime' in df.columns:
        df['runtime'] = pd.to_numeric(df['runtime'], errors='coerce')
    if 'vote_average' in df.columns:
        df['vote_average'] = pd.to_numeric(df['vote_average'], errors='coerce')
    if 'vote_count' in df.columns:
        df['vote_count'] = pd.to_numeric(df['vote_count'], errors='coerce')

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    categorical_cols = df.select_dtypes(include=['object']).columns
    df[categorical_cols] = df[categorical_cols].fillna('Unknown')
    df_clean = df.copy()

    if 'budget' in df_clean.columns and 'revenue' in df_clean.columns:
        df_clean = df_clean[(df_clean['budget'] > 0) & (df_clean['revenue'] > 0)]

    st.write(f"Dataset after cleaning: {df_clean.shape[0]} movies")
    custom_subheader("EXPLORATORY DATA ANALYSIS")
    st.write("**Basic Statistics:**")
    st.write(df_clean.describe())

    col1, col2 = st.columns(2)
    with col1:
        if 'revenue' in df_clean.columns:
            st.write(f"**Revenue Statistics:**")
            st.write(f"Mean: ${df_clean['revenue'].mean():,.2f}")
            st.write(f"Median: ${df_clean['revenue'].median():,.2f}")
            st.write(f"Std Dev: ${df_clean['revenue'].std():,.2f}")

    with col2:
        if 'budget' in df_clean.columns:
            st.write(f"**Budget Statistics:**")
            st.write(f"Mean: ${df_clean['budget'].mean():,.2f}")
            st.write(f"Median: ${df_clean['budget'].median():,.2f}")

    fig_eda = plt.figure(figsize=(18, 12))

    if 'release_date' in df_clean.columns:
        plt.subplot(3, 3, 1)
        df_clean['year'] = pd.to_datetime(df_clean['release_date'], errors='coerce').dt.year
        year_counts = df_clean['year'].value_counts().sort_index()
        plt.plot(year_counts.index, year_counts.values, linewidth=2, color='blue')
        plt.title('Movies Released Per Year', fontweight='bold')
        plt.grid(True, alpha=0.3)

    if 'vote_average' in df_clean.columns:
        plt.subplot(3, 3, 2)
        plt.hist(df_clean['vote_average'], bins=30, edgecolor='black', alpha=0.7, color='green')
        plt.title('Distribution of Ratings', fontweight='bold')
        plt.grid(True, alpha=0.3)

    if 'runtime' in df_clean.columns:
        plt.subplot(3, 3, 3)
        plt.hist(df_clean['runtime'], bins=50, edgecolor='black', alpha=0.7, color='orange')
        plt.title('Distribution of Runtime', fontweight='bold')
        plt.grid(True, alpha=0.3)

    if 'vote_count' in df_clean.columns:
        plt.subplot(3, 3, 4)
        plt.hist(df_clean['vote_count'], bins=50, edgecolor='black', alpha=0.7, color='purple')
        plt.title('Distribution of Vote Count', fontweight='bold')
        plt.grid(True, alpha=0.3)

    if 'revenue' in df_clean.columns:
        plt.subplot(3, 3, 5)
        plt.hist(df_clean['revenue'] / 1e6, bins=50, edgecolor='black', alpha=0.7, color='red')
        plt.title('Distribution of Revenue (Millions)', fontweight='bold')
        plt.grid(True, alpha=0.3)

    if 'budget' in df_clean.columns:
        plt.subplot(3, 3, 6)
        plt.hist(df_clean['budget'] / 1e6, bins=50, edgecolor='black', alpha=0.7, color='teal')
        plt.title('Distribution of Budget (Millions)', fontweight='bold')
        plt.grid(True, alpha=0.3)

    if 'budget' in df_clean.columns and 'revenue' in df_clean.columns:
        plt.subplot(3, 3, 7)
        sample_scatter = df_clean.sample(n=min(1000, len(df_clean)), random_state=42)
        plt.scatter(sample_scatter['budget'] / 1e6, sample_scatter['revenue'] / 1e6, alpha=0.5, color='brown')
        plt.xlabel('Budget (M)')
        plt.ylabel('Revenue (M)')
        plt.title('Budget vs Revenue', fontweight='bold')
        plt.grid(True, alpha=0.3)

    if 'vote_average' in df_clean.columns and 'revenue' in df_clean.columns:
        plt.subplot(3, 3, 8)
        sample_scatter = df_clean.sample(n=min(1000, len(df_clean)), random_state=42)
        plt.scatter(sample_scatter['vote_average'], sample_scatter['revenue'] / 1e6, alpha=0.5, color='darkgreen')
        plt.xlabel('Rating')
        plt.ylabel('Revenue (M)')
        plt.title('Rating vs Revenue', fontweight='bold')
        plt.grid(True, alpha=0.3)

    if 'original_language' in df_clean.columns:
        plt.subplot(3, 3, 9)
        top_languages = df_clean['original_language'].value_counts().head(10)
        plt.barh(range(len(top_languages)), top_languages.values, color='navy')
        plt.yticks(range(len(top_languages)), top_languages.index)
        plt.title('Top 10 Languages', fontweight='bold')
        plt.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    st.pyplot(fig_eda)

    custom_subheader("FEATURE ENGINEERING")
    if 'budget' in df_clean.columns and 'revenue' in df_clean.columns:
        df_clean['profit'] = df_clean['revenue'] - df_clean['budget']
        df_clean['roi'] = (df_clean['profit'] / df_clean['budget']) * 100

    if 'revenue' in df_clean.columns:
        revenue_median = df_clean['revenue'].median()
        df_clean['success_binary'] = (df_clean['revenue'] > revenue_median).astype(int)
        revenue_25 = df_clean['revenue'].quantile(0.25)
        revenue_75 = df_clean['revenue'].quantile(0.75)
        
        def categorize_success(rev):
            if rev < revenue_25:
                return 'Flop'
            elif rev < revenue_median:
                return 'Average'
            elif rev < revenue_75:
                return 'Hit'
            else:
                return 'Blockbuster'
        
        df_clean['success_category'] = df_clean['revenue'].apply(categorize_success)
        st.write("**Success Category Distribution:**")
        st.write(df_clean['success_category'].value_counts())

    custom_subheader("DATA PREPARATION FOR MACHINE LEARNING")
    features_for_ml = []
    if 'year' in df_clean.columns: features_for_ml.append('year')
    if 'budget' in df_clean.columns: features_for_ml.append('budget')
    if 'runtime' in df_clean.columns: features_for_ml.append('runtime')
    if 'vote_average' in df_clean.columns: features_for_ml.append('vote_average')
    if 'vote_count' in df_clean.columns: features_for_ml.append('vote_count')
    if 'popularity' in df_clean.columns:
        df_clean['popularity'] = pd.to_numeric(df_clean['popularity'], errors='coerce')
        df_clean['popularity'] = df_clean['popularity'].fillna(df_clean['popularity'].median())
        features_for_ml.append('popularity')

    features_for_ml = [f for f in features_for_ml if f in df_clean.columns]
    st.write(f"Features selected for ML: {features_for_ml}")    
    sample_size = min(15000, len(df_clean))
    df_sample = df_clean.sample(n=sample_size, random_state=42)
    st.write(f"Using {sample_size} movies for model training")

    custom_subheader("REGRESSION - REVENUE PREDICTION")
    X_reg = df_sample[features_for_ml].copy()
    y_reg = df_sample['revenue'].copy()
    X_reg = X_reg.fillna(X_reg.mean())
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    scaler_reg = StandardScaler()
    X_train_reg_scaled = scaler_reg.fit_transform(X_train_reg)
    X_test_reg_scaled = scaler_reg.transform(X_test_reg)
    lr_model = LinearRegression()
    lr_model.fit(X_train_reg_scaled, y_train_reg)
    y_pred_lr = lr_model.predict(X_test_reg_scaled)

    mse_lr = mean_squared_error(y_test_reg, y_pred_lr)
    rmse_lr = np.sqrt(mse_lr)
    r2_lr = r2_score(y_test_reg, y_pred_lr)
    st.write(f"**RMSE:** ${rmse_lr:,.2f}")
    st.write(f"**R² Score:** {r2_lr:.4f}")

    fig_reg = plt.figure(figsize=(16, 6))
    plt.subplot(1, 2, 1)
    plt.scatter(y_test_reg / 1e6, y_pred_lr / 1e6, alpha=0.5, s=30)
    plt.plot([y_test_reg.min()/1e6, y_test_reg.max()/1e6], [y_test_reg.min()/1e6, y_test_reg.max()/1e6], 'r--', lw=3)
    plt.title(f'Actual vs Predicted Revenue (R²={r2_lr:.2f})', fontweight='bold')
    plt.grid(True, alpha=0.3)
    feature_importance = pd.DataFrame({'Feature': features_for_ml, 'Importance': np.abs(lr_model.coef_)}).sort_values('Importance', ascending=False)
    
    plt.subplot(1, 2, 2)
    plt.barh(range(len(feature_importance)), feature_importance['Importance'], color='steelblue')
    plt.yticks(range(len(feature_importance)), feature_importance['Feature'])
    plt.title('Feature Importances', fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')    
    st.pyplot(fig_reg)

    custom_subheader("CLASSIFICATION - SUCCESS PREDICTION")
    X_clf = df_sample[features_for_ml].copy()
    y_clf = df_sample['success_category'].copy()
    X_clf = X_clf.fillna(X_clf.mean())
    le = LabelEncoder()
    y_clf_encoded = le.fit_transform(y_clf)
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X_clf, y_clf_encoded, test_size=0.2, random_state=42, stratify=y_clf_encoded)

    scaler_clf = StandardScaler()
    X_train_clf_scaled = scaler_clf.fit_transform(X_train_clf)
    X_test_clf_scaled = scaler_clf.transform(X_test_clf)
    results = {}
    
    st.markdown("### 1. Logistic Regression")
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train_clf_scaled, y_train_clf)
    y_pred_log = log_reg.predict(X_test_clf_scaled)
    
    acc_log = accuracy_score(y_test_clf, y_pred_log)
    prec_log = precision_score(y_test_clf, y_pred_log, average='weighted', zero_division=0)
    rec_log = recall_score(y_test_clf, y_pred_log, average='weighted', zero_division=0)
    f1_log = f1_score(y_test_clf, y_pred_log, average='weighted', zero_division=0)    
    results['Logistic Regression'] = {'Accuracy': acc_log, 'Precision': prec_log, 'Recall': rec_log, 'F1-Score': f1_log, 'predictions': y_pred_log}
    st.write(f"Accuracy: {acc_log:.4f} | Precision: {prec_log:.4f} | Recall: {rec_log:.4f} | F1: {f1_log:.4f}")

    st.markdown("### 2. K-Nearest Neighbors")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_clf_scaled, y_train_clf)
    y_pred_knn = knn.predict(X_test_clf_scaled)    
    acc_knn = accuracy_score(y_test_clf, y_pred_knn)
    prec_knn = precision_score(y_test_clf, y_pred_knn, average='weighted', zero_division=0)
    rec_knn = recall_score(y_test_clf, y_pred_knn, average='weighted', zero_division=0)
    f1_knn = f1_score(y_test_clf, y_pred_knn, average='weighted', zero_division=0)
    
    results['K-Nearest Neighbors'] = {'Accuracy': acc_knn, 'Precision': prec_knn, 'Recall': rec_knn, 'F1-Score': f1_knn, 'predictions': y_pred_knn}
    st.write(f"Accuracy: {acc_knn:.4f} | Precision: {prec_knn:.4f} | Recall: {rec_knn:.4f} | F1: {f1_knn:.4f}")
    st.markdown("### 3. Naive Bayes")
    nb = GaussianNB()
    nb.fit(X_train_clf_scaled, y_train_clf)
    y_pred_nb = nb.predict(X_test_clf_scaled)
    
    acc_nb = accuracy_score(y_test_clf, y_pred_nb)
    prec_nb = precision_score(y_test_clf, y_pred_nb, average='weighted', zero_division=0)
    rec_nb = recall_score(y_test_clf, y_pred_nb, average='weighted', zero_division=0)
    f1_nb = f1_score(y_test_clf, y_pred_nb, average='weighted', zero_division=0)    
    results['Naive Bayes'] = {'Accuracy': acc_nb, 'Precision': prec_nb, 'Recall': rec_nb, 'F1-Score': f1_nb, 'predictions': y_pred_nb}
    st.write(f"Accuracy: {acc_nb:.4f} | Precision: {prec_nb:.4f} | Recall: {rec_nb:.4f} | F1: {f1_nb:.4f}")

    custom_subheader("MODEL COMPARISON")
    results_df = pd.DataFrame(results).T
    st.dataframe(results_df)
    best_model_name = results_df['Accuracy'].idxmax()
    st.success(f"**Best Performing Model:** {best_model_name} with Accuracy: {results_df.loc[best_model_name, 'Accuracy']:.4f}")
    fig_clf = plt.figure(figsize=(18, 12))
    
    plt.subplot(2, 2, 1)
    x_pos = np.arange(len(results_df))
    width = 0.2
    plt.bar(x_pos - 1.5*width, results_df['Accuracy'], width, label='Accuracy', color='blue')
    plt.bar(x_pos - 0.5*width, results_df['Precision'], width, label='Precision', color='green')
    plt.bar(x_pos + 0.5*width, results_df['Recall'], width, label='Recall', color='orange')
    plt.bar(x_pos + 1.5*width, results_df['F1-Score'], width, label='F1-Score', color='red')
    plt.xticks(x_pos, results_df.index)
    plt.legend()
    plt.title('Model Performance Comparison', fontweight='bold')
    model_names = list(results.keys())
    
    plt.subplot(2, 2, 2)
    sns.heatmap(confusion_matrix(y_test_clf, results[model_names[0]]['predictions']), annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f'{model_names[0]} Confusion Matrix', fontweight='bold')

    plt.subplot(2, 2, 3)
    sns.heatmap(confusion_matrix(y_test_clf, results[model_names[1]]['predictions']), annot=True, fmt='d', cmap='Greens', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f'{model_names[1]} Confusion Matrix', fontweight='bold')

    plt.subplot(2, 2, 4)
    sns.heatmap(confusion_matrix(y_test_clf, results[model_names[2]]['predictions']), annot=True, fmt='d', cmap='Oranges', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f'{model_names[2]} Confusion Matrix', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig_clf)

    custom_subheader("KEY INSIGHTS AND FINDINGS")
    st.write(f"1. Total movies analyzed: {len(df_clean)}")
    st.write(f"2. Average movie revenue: ${df_clean['revenue'].mean():,.2f}")
    st.write(f"3. Best classification model: {best_model_name}")
    st.write(f"4. Revenue prediction R² score: {r2_lr:.4f}")

    st.markdown("---")
    custom_subheader("Predict Your Own Movie Success")    
    col1, col2 = st.columns(2)
    with col1:
        user_year = st.number_input("Release Year", min_value=1900, max_value=2030, value=2024)
        user_budget = st.number_input("Budget ($)", min_value=0, value=1000000)
        user_runtime = st.number_input("Runtime (minutes)", min_value=0, value=90)
    
    with col2:
        user_vote_avg = st.slider("Expected Vote Average", 0.0, 10.0, 6.0)
        user_vote_count = st.number_input("Expected Vote Count", min_value=0, value=100)
        user_popularity = st.number_input("Expected Popularity Score", min_value=0.0, value=5.0)

    if st.button("Predict"):
        input_data = pd.DataFrame({
            'year': [user_year],
            'budget': [user_budget],
            'runtime': [user_runtime],
            'vote_average': [user_vote_avg],
            'vote_count': [user_vote_count],
            'popularity': [user_popularity]
        })
        input_data = input_data[features_for_ml] 
        input_scaled_reg = scaler_reg.transform(input_data)
        predicted_revenue = lr_model.predict(input_scaled_reg)[0]
        input_scaled_clf = scaler_clf.transform(input_data)
        if best_model_name == 'Logistic Regression':
            best_clf_model = log_reg
        elif best_model_name == 'K-Nearest Neighbors':
            best_clf_model = knn
        else:
            best_clf_model = nb

        predicted_category_encoded = best_clf_model.predict(input_scaled_clf)
        predicted_category = le.inverse_transform(predicted_category_encoded)[0]

        st.success(f"**Predicted Revenue:** ${predicted_revenue:,.2f}")
        st.success(f"**Predicted Success Category:** {predicted_category}")

except FileNotFoundError:
    st.error("Error: 'movies_metadata.csv' not found. Please upload the dataset.")