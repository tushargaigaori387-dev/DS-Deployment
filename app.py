import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# 1. APP CONFIGURATION
# ----------------------------
st.set_page_config(page_title="Retail Customer Segmenter", layout="wide")

# ----------------------------
# 2. MODEL LOADING (Optimized with Caching)
# ----------------------------
# Why: Loading from .pkl ensures the app uses the exact same math as your Jupyter Notebook.
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('models/kmeans_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        pca = joblib.load('models/pca_model.pkl')
        return model, scaler, pca
    except:
        st.error("Error: Models not found in 'models/' folder. Please run your 'Save Model' cell in the notebook.")
        return None, None, None

kmeans, scaler, pca_model = load_assets()

# ----------------------------
# 3. APP HEADER
# ----------------------------
st.title("Customer Segmentation ")
st.markdown("""
    This application uses a **PCA-Optimized K-Means Model** to categorize customers into 4 distinct business personas. 
    Enter the customer details in the sidebar to predict their segment and recommended marketing strategy.
""")

# ----------------------------
# 4. SIDEBAR INPUTS
# ----------------------------
st.sidebar.header(" Customer Attributes")

def get_user_input():
    income = st.sidebar.number_input("Annual Income ($)", min_value=0, max_value=200000, value=50000)
    age = st.sidebar.slider("Age", 18, 90, 45)
    total_spent = st.sidebar.number_input("Total Spending ($)", min_value=0, max_value=10000, value=500)
    children = st.sidebar.selectbox("Number of Children", [0, 1, 2, 3])
    tenure = st.sidebar.slider("Tenure (Days as Customer)", 0, 1000, 300)
    web_visits = st.sidebar.slider("Monthly Web Visits", 0, 20, 5)
    
    edu = st.sidebar.selectbox("Education Level", ["Basic", "2n Cycle", "Graduation", "Master", "PhD"])
    edu_map = {"Basic": 0, "2n Cycle": 1, "Graduation": 2, "Master": 3, "PhD": 4}
    
    # Feature order must match training dataset order
    data = {
        'Income': income,
        'Age': age,
        'Total_Spent': total_spent,
        'Children': children,
        'Tenure_Days': tenure,
        'NumWebVisitsMonth': web_visits,
        'Education': edu_map[edu]
    }
    return pd.DataFrame(data, index=[0])

input_data = get_user_input()

# ----------------------------
# 5. PREDICTION PIPELINE
# ----------------------------
if st.sidebar.button("Predict Segment"):
    if kmeans:
        # A. Copy data to avoid modifying original input
        processed_data = input_data.copy()
        
        # B. Log Transformation (Crucial: Matches your optimized approach)
        processed_data['Total_Spent'] = np.log1p(processed_data['Total_Spent'])
        
        # C. Feature Scaling
        scaled_data = scaler.transform(processed_data)
        
        # D. PCA Transformation (Reduces 7 features to 3 components)
        pca_input = pca_model.transform(scaled_data)
        
        # E. Final Prediction
        cluster_id = kmeans.predict(pca_input)[0]

        # ----------------------------
        # 6. BUSINESS PERSONA MAPPING
        # ----------------------------
        # Defining personas based on your specific requirements
        persona_info = {
            0: {
                "name": "Middle-aged Conservative Spenders",
                "color": "#3498db",
                "desc": "Moderate income, low spending, stable customers.",
                "focus": "Budget-friendly bundles, Loyalty discounts, Reminder-based campaigns."
            },
            1: {
                "name": "Senior Loyal High Spenders",
                "color": "#2ecc71",
                "desc": "Long-term, loyal customers with strong purchasing power.",
                "focus": "Retention & rewards, Personalized recommendations, Priority support."
            },
            2: {
                "name": "Premium Buyers",
                "color": "#9b59b6",
                "desc": "Wealthy, decisive buyers who spend heavily but browse less.",
                "focus": "Premium & luxury products, Exclusive/VIP offers, One-click journeys."
            },
            3: {
                "name": "Digital Budget Explorers",
                "color": "#e67e22",
                "desc": "High Web Visits but low actual conversion.",
                "focus": "Coupons & flash sales, Retargeting ads, Cart-abandonment offers."
            }
        }

        result = persona_info[cluster_id]

        # ----------------------------
        # 7. RESULTS DISPLAY
        # ----------------------------
        st.subheader("Results")
        col1, col2 = st.columns([1, 1.5])

        with col1:
            st.metric(label="Cluster ID", value=f"Group {cluster_id}")
            st.markdown(f"### <span style='color:{result['color']}'>{result['name']}</span>", unsafe_allow_html=True)
            
        with col2:
            st.success(f"**Description:** {result['desc']}")
            st.info(f"**Marketing Focus:** {result['focus']}")

        # Visualization of current point in PCA space
        st.divider()
        st.write("### PCA Mapping (New Customer Position)")
        
        fig, ax = plt.subplots(figsize=(8, 4))
        # Plotting the current user's location on a 2D PCA plot
        plt.scatter(pca_input[0, 0], pca_input[0, 1], c=result['color'], s=250, marker='X', edgecolors='black')
        plt.title(f"Position in PCA Space: PC1 (Wealth) vs PC2 (Demographics)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        st.pyplot(fig)
    else:
        st.warning("Please upload the model files to the 'models/' folder.")
