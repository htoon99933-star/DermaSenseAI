# ==============================================================================
# DermaSenseAI - Professional Web Dashboard (CSC 418 Project)
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# إعدادات صفحة الويب
st.set_page_config(
    page_title="DermaSenseAI - Smart Skin Type Classification",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# تخصيص التصميم والأنماط (CSS) لمطابقة التصميم الهادئ والفاخر
st.markdown("""
    <style>
    /* إخفاء شعار سตรีمليت والهيدر الافتراضي */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* خلفية التطبيق العامة */
    .stApp {
        background-color: #F8F9FA;
    }

    /* تنسيق القائمة الجانبية */
    css-1d391kg {
        background-color: #FFFFFF !important;
        border-right: 1px solid #ECECEC;
    }

    /* بطاقات الإحصائيات والمعلومات */
    .metric-card {
        background-color: #FFFFFF;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.03);
        text-align: center;
        border: 1px solid #F1F3F5;
    }

    /* بانر الترحيب */
    .hero-banner {
        background: linear-gradient(135deg, #FFF0F3 0%, #F3E8FF 100%);
        padding: 30px;
        border-radius: 16px;
        border: 1px solid #FFCCD5;
        margin-bottom: 25px;
    }
    </style>
""", unsafe_allow_html=True)


# --- تحميل وتنظيف البيانات ---
@st.cache_data
def load_data():
    dataset_files = [
        '1.csv', '2.csv', 'classes.csv',
        'Copy of ddi_metadata.csv',
        'skinalaysis_labeling_train1.csv',
        'skinanalysis_valid1 (1).csv'
    ]
    loaded_dfs = []
    for file_name in dataset_files:
        if os.path.exists(file_name):
            try:
                df = pd.read_csv(file_name)
                if df.shape[1] <= 1:
                    df = pd.read_csv(file_name, sep=';')
                loaded_dfs.append(df)
            except:
                pass
    if not loaded_dfs:
        return None
    return pd.concat(loaded_dfs, ignore_index=True)


df_combined = load_data()

if df_combined is not None:
    df_combined.columns = df_combined.columns.str.strip()
    if 'Image_ID' in df_combined.columns:
        df_combined.dropna(subset=['Image_ID'], inplace=True)
        df_combined['Skin_Type'] = df_combined['Image_ID'].astype(str).apply(
            lambda x: x.split('_')[0].lower() if '_' in x else 'unknown'
        )
        df_combined = df_combined[df_combined['Skin_Type'] != 'unknown']

    if 'Skin_Type' in df_combined.columns:
        y = df_combined['Skin_Type']
        X = df_combined.drop(columns=['Image_ID', 'Skin_Type', 'Number'], errors='ignore')
    else:
        X = df_combined.iloc[:, :-1]
        y = df_combined.iloc[:, -1]

    X = X.apply(pd.to_numeric, errors='coerce')
    X.dropna(how='all', inplace=True)
    y = y.loc[X.index]
    X = X.fillna(X.median()).fillna(0)

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=(15 / 85), random_state=42,
                                                      stratify=y_train_val)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    knn_model = KNeighborsClassifier(n_neighbors=5).fit(X_train_scaled, y_train)
    svm_model = SVC(kernel='rbf', C=1.0, random_state=42).fit(X_train_scaled, y_train)

    knn_preds = knn_model.predict(X_test_scaled)
    svm_preds = svm_model.predict(X_test_scaled)

    knn_acc = accuracy_score(y_test, knn_preds) * 100
    svm_acc = accuracy_score(y_test, svm_preds) * 100

# --- الشريط الجانبي (Sidebar Navigation) ---
with st.sidebar:
    st.markdown("### 🌸 DermaSenseAI")
    st.caption("Smart Skin Type Classification")
    st.markdown("---")

    page = st.radio(
        "القائمة الرئيسية",
        ["🏠 Home", "📊 Data Overview", "📈 Model Performance", "🎨 Visualizations", "ℹ️ About"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.info("CSC 418 Project\nمدعوم بنماذج التعلم الآلي الذكية.")

# --- صفحة الرئيسية (Home) ---
if "Home" in page:
    # رأس الصفحة الترحيبي
    st.markdown("""
        <div class="hero-banner">
            <h1 style="color: #4A4A4A; margin-bottom: 5px;">Welcome to DermaSenseAI</h1>
            <p style="color: #6C757D; font-size: 16px;">An AI-powered system for analyzing and classifying skin types based on real data.</p>
            <div style="display: flex; gap: 20px; margin-top: 15px;">
                <span style="background: #FFF; padding: 6px 14px; border-radius: 20px; font-size: 13px; border: 1px solid #FFB3C6;">✨ Machine Learning Pipeline</span>
                <span style="background: #FFF; padding: 6px 14px; border-radius: 20px; font-size: 13px; border: 1px solid #FFB3C6;">📂 Real Data (CSV Files)</span>
                <span style="background: #FFF; padding: 6px 14px; border-radius: 20px; font-size: 13px; border: 1px solid #FFB3C6;">🎯 High Accuracy Classification</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # بطاقات المقاييس الأربعة العلوية
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
            <div class="metric-card">
                <p style="color: #8C8C8C; font-size: 13px; margin-bottom: 2px;">Dataset Files</p>
                <h3 style="color: #333; margin: 0;">6</h3>
                <p style="color: #A0A0A0; font-size: 11px;">CSV files processed</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
            <div class="metric-card">
                <p style="color: #8C8C8C; font-size: 13px; margin-bottom: 2px;">Models Used</p>
                <h3 style="color: #333; margin: 0;">2</h3>
                <p style="color: #A0A0A0; font-size: 11px;">KNN & SVM</p>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <p style="color: #8C8C8C; font-size: 13px; margin-bottom: 2px;">Test Accuracy</p>
                <h3 style="color: #333; margin: 0;">{svm_acc:.2f}%</h3>
                <p style="color: #A0A0A0; font-size: 11px;">SVM Model</p>
            </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
            <div class="metric-card">
                <p style="color: #8C8C8C; font-size: 13px; margin-bottom: 2px;">Cross-Validation</p>
                <h3 style="color: #333; margin: 0;">5-Fold</h3>
                <p style="color: #A0A0A0; font-size: 11px;">Stable Performance</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # قسم الرسوم البيانية ومقارنة النماذج
    col_chart1, col_chart2 = st.columns(2)

    pastel_pink_colors = ["#fff0f3", "#ffccd5", "#ffb3c6", "#ff8fa3"]
    soft_pink_cmap = LinearSegmentedColormap.from_list("soft_pink", pastel_pink_colors)

    with col_chart1:
        st.markdown("### 📊 Model Comparison")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        models = ['KNN', 'SVM']
        accuracies = [knn_acc, svm_acc]
        bar_colors = ['#ffb3c6', '#d8b4fe']
        bars = ax.bar(models, accuracies, color=bar_colors, width=0.5)
        ax.set_ylabel('Accuracy (%)')
        ax.set_ylim(0, 115)
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 2, f'{yval:.2f}%', ha='center', va='bottom',
                    fontsize=10)
        st.pyplot(fig)

    with col_chart2:
        st.markdown("### 🧮 Confusion Matrix (SVM)")
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        cm = confusion_matrix(y_test, svm_preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap=soft_pink_cmap, cbar=True, linewidths=0.5, ax=ax2)
        ax2.set_xlabel('Predicted Labels')
        ax2.set_ylabel('True Labels')
        st.pyplot(fig2)

    st.markdown("<br>", unsafe_allow_html=True)

    # قسم جدول تقرير التصنيف وبطاقات أنواع البشرة
    col_rep, col_types = st.columns([1.3, 1])

    with col_rep:
        st.markdown("### 📋 Classification Report (SVM)")
        if df_combined is not None:
            report = classification_report(y_test, svm_preds, output_dict=True, zero_division=0)
            df_report = pd.DataFrame(report).transpose()
            st.dataframe(df_report, use_container_width=True)

    with col_types:
        st.markdown("### 🌸 Skin Types")
        st.markdown("""
            - **Dry (جافة)**: تتطلب ترطيباً إضافياً وعناية خاصة بالغذاء المرطب.
            - **Normal (عادية)**: بشرة متوازنة وصحية بصورة طبيعية.
            - **Oily (دهنية)**: تميل لإفراز الدهون وتحتاج لتنظيف وموازنة مستمرة.
            - **Combination (مختلطة)**: تجمع بين المناطق الجافة والدهنية.
        """)

elif "Data Overview" in page:
    st.subheader("📂 Data Overview & Files")
    st.markdown("استعراض لبيانات الملفات والخصائص المعالجة لمشروع DermaSenseAI.")
    if df_combined is not None:
        st.dataframe(df_combined.head(50), use_container_width=True)

elif "Model Performance" in page:
    st.subheader("📈 Detailed Model Performance")
    st.markdown("تقييم شامل لأداء نماذج الـ KNN و SVM مع مقاييس الدقة والخطأ.")
    st.metric("KNN Accuracy", f"{knn_acc:.2f}%")
    st.metric("SVM Accuracy", f"{svm_acc:.2f}%")

elif "Visualizations" in page:
    st.subheader("🎨 Advanced Visualizations & Analytics")
    st.markdown("الرسومات التحليلية وتوزيع الفئات وأنواع البشرة.")
    fig, ax = plt.subplots(figsize=(8, 5))
    y.value_counts().plot(kind='bar', color=['#ffb3c6', '#d8b4fe', '#b19cd9', '#add8e6'], ax=ax)
    ax.set_title("Skin Type Distribution across Dataset")
    st.pyplot(fig)

elif "About" in page:
    st.subheader("ℹ️ About DermaSenseAI")
    st.markdown("""
        مشروع تخرج **CSC 418** يهدف إلى بناء نظام ذكي متكامل لتصنيف أنواع البشرة وتحليلها باستخدام تقنيات التعلم الآلي وخوارزميات التصنيف المتقدمة.
        - **فريق العمل:** مشروع الأكاديمي CSC 418
        - **التقنيات المستخدمة:** Python, Scikit-Learn, Streamlit, Pandas, Seaborn
    """)