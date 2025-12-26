import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import plotly.express as px
import plotly.graph_objects as go
import warnings
import numpy as np
import os

# Attempt optional sklearn imports (may fail if SciPy is incompatible)
SKLEARN_AVAILABLE = True
try:
	from sklearn.model_selection import train_test_split
	from sklearn.preprocessing import StandardScaler, OneHotEncoder
	from sklearn.impute import SimpleImputer
	from sklearn.compose import ColumnTransformer
	from sklearn.pipeline import Pipeline
	from sklearn.linear_model import LogisticRegression
	from sklearn.ensemble import RandomForestClassifier
except Exception as _sk_err:
	SKLEARN_AVAILABLE = False

# Suppress sklearn version warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
	page_title="🏦 Loan Approval System",
	page_icon="🏦",
	layout="wide",
	initial_sidebar_state="expanded"
)

# -------------------------
# Custom CSS for better UI
# -------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #2E86C1;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    
    .step-header {
        font-size: 2rem;
        font-weight: bold;
        color: #2E86C1;
        margin-bottom: 1rem;
        border-bottom: 3px solid #2E86C1;
        padding-bottom: 0.5rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .success-card {
        background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    
    .error-card {
        background: linear-gradient(135deg, #f44336 0%, #d32f2f 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    
    .form-container {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    
    .button-primary {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-size: 1.1rem;
        font-weight: bold;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    .button-primary:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.3);
    }
    
    .button-secondary {
        background: linear-gradient(135deg, #6c757d 0%, #5a6268 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-size: 1.1rem;
        font-weight: bold;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# -------------------------
# Retrain model function for compatibility issues
# -------------------------
def retrain_model():
	"""Retrain the model with current sklearn version to fix compatibility issues"""
	if not SKLEARN_AVAILABLE:
		return None, "scikit-learn/SciPy not available on this environment"
	try:
		# Load the training data
		df = pd.read_csv("loan_sanction_train.csv")
		
		# Prepare the data
		df_clean = df.copy()
		df_clean['Loan_Status'] = df_clean['Loan_Status'].map({'Y': 1, 'N': 0})
		
		# Define features and target
		features = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 
		           'Credit_History', 'Dependents', 'ApplicantIncome', 'CoapplicantIncome', 
		           'LoanAmount', 'Loan_Amount_Term']
		target = 'Loan_Status'
		
		X = df_clean[features]
		y = df_clean[target]
		
		# Define preprocessing steps
		categorical_features = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Dependents']
		numerical_features = ['Credit_History', 'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
		
		# Create preprocessing pipeline
		numerical_transformer = Pipeline(steps=[
			('imputer', SimpleImputer(strategy='median')),
			('scaler', StandardScaler())
		])
		
		categorical_transformer = Pipeline(steps=[
			('imputer', SimpleImputer(strategy='most_frequent')),
			('onehot', OneHotEncoder(handle_unknown='ignore'))
		])
		
		preprocessor = ColumnTransformer(
			transformers=[
				('num', numerical_transformer, numerical_features),
				('cat', categorical_transformer, categorical_features)
			]
		)
		
		# Create the model pipeline
		model = Pipeline(steps=[
			('preprocessor', preprocessor),
			('classifier', LogisticRegression(random_state=42, max_iter=1000))
		])
		
		# Train the model
		model.fit(X, y)
		
		# Save the new model
		with open("loan_model_retrained.pkl", "wb") as f:
			pickle.dump(model, f)
		
		return model, None
		
	except Exception as e:
		return None, f"Error retraining model: {str(e)}"

# -------------------------
# Load trained ML model with error handling
# -------------------------
@st.cache_resource
def load_model():
	# If sklearn stack is not available, skip loading
	if not SKLEARN_AVAILABLE:
		return None, "scikit-learn/SciPy not available; using rule-based fallback"
	# First try to load the retrained model if it exists
	if os.path.exists("loan_model_retrained.pkl"):
		try:
			with open("loan_model_retrained.pkl", "rb") as f:
				model = pickle.load(f)
			return model, None
		except Exception:
			pass
	
	# Try to load the original model
	try:
		with open("loan_model.pkl", "rb") as f:
			model = pickle.load(f)
		
		# Test the model with a sample prediction to ensure it works
		try:
			# Create a sample input for testing
			sample_data = pd.DataFrame([{
				'Gender': 'Male',
				'Married': 'No',
				'Education': 'Graduate',
				'Self_Employed': 'No',
				'Property_Area': 'Urban',
				'Credit_History': 1,
				'Dependents': '0',
				'ApplicantIncome': 5000,
				'CoapplicantIncome': 0,
				'LoanAmount': 100000,
				'Loan_Amount_Term': 360
			}])
			
			# Test prediction
			_ = model.predict(sample_data)
			_ = model.predict_proba(sample_data)
			
		except Exception as test_error:
			# If there's a compatibility issue, retrain the model
			if "_fit_dtype" in str(test_error) or "AttributeError" in str(type(test_error).__name__):
				st.warning("⚠️ Model compatibility issue detected. Retraining model with current sklearn version...")
				retrained_model, retrain_error = retrain_model()
				if retrained_model is not None:
					return retrained_model, None
				else:
					return None, f"Failed to retrain model: {retrain_error}"
			else:
				raise test_error
		
		return model, None
	except FileNotFoundError:
		return None, "Model file 'loan_model.pkl' not found. Please ensure the model file is in the root directory."
	except Exception as e:
		return None, f"Error loading model: {str(e)}"

model, model_error = load_model()

# -------------------------
# Initialize session state
# -------------------------
def init_state():
	if "step" not in st.session_state:
		st.session_state.step = 1
	if "form" not in st.session_state:
		st.session_state.form = {}
	if "show_plots" not in st.session_state:
		st.session_state.show_plots = False
	if "form_errors" not in st.session_state:
		st.session_state.form_errors = {}

# -------------------------
# Form validation
# -------------------------
def validate_form(form_data):
	errors = {}
	
	if form_data.get("ApplicantIncome", 0) <= 0:
		errors["ApplicantIncome"] = "Applicant income must be greater than 0"
	
	if form_data.get("LoanAmount", 0) <= 0:
		errors["LoanAmount"] = "Loan amount must be greater than 0"
	
	if form_data.get("Loan_Amount_Term", 0) <= 0:
		errors["Loan_Amount_Term"] = "Loan term must be greater than 0"
	
	return errors

# -------------------------
# Step 1: Start Page
# -------------------------
def start_page():
	st.markdown('<h1 class="main-header">🏦 Home Loan Approval System</h1>', unsafe_allow_html=True)
	st.markdown('<p class="sub-header">A comprehensive wizard to check your loan approval status with detailed analysis</p>', unsafe_allow_html=True)
	
	# Add some visual appeal
	col1, col2, col3 = st.columns([1, 2, 1])
	with col2:
		st.markdown("""
		<div style="text-align: center; margin: 2rem 0;">
			<div style="font-size: 4rem; margin-bottom: 1rem;">🏦</div>
			<h3 style="color: #2E86C1;">Quick & Easy Loan Assessment</h3>
			<p style="color: #666;">Get instant loan approval predictions with our advanced ML model</p>
		</div>
		""", unsafe_allow_html=True)
		
		if st.button("🚀 Start Loan Application", use_container_width=True, type="primary"):
			st.session_state.step = 2
			st.rerun()
	
	# Add features section
	st.markdown("---")
	st.markdown("### ✨ Features")
	
	col1, col2, col3 = st.columns(3)
	with col1:
		st.markdown("""
		<div style="text-align: center; padding: 1rem;">
			<div style="font-size: 2rem; margin-bottom: 0.5rem;">🤖</div>
			<h4>AI-Powered</h4>
			<p>Advanced machine learning model for accurate predictions</p>
		</div>
		""", unsafe_allow_html=True)
	
	with col2:
		st.markdown("""
		<div style="text-align: center; padding: 1rem;">
			<div style="font-size: 2rem; margin-bottom: 0.5rem;">📊</div>
			<h4>Data Analytics</h4>
			<p>Comprehensive analysis and visualization tools</p>
		</div>
		""", unsafe_allow_html=True)
	
	with col3:
		st.markdown("""
		<div style="text-align: center; padding: 1rem;">
			<div style="font-size: 2rem; margin-bottom: 0.5rem;">⚡</div>
			<h4>Instant Results</h4>
			<p>Get your loan approval status in seconds</p>
		</div>
		""", unsafe_allow_html=True)

# -------------------------
# Step 2: Questions Page
# -------------------------
def questions_page():
	st.markdown('<h2 class="step-header">📝 Step 2: Enter Your Details</h2>', unsafe_allow_html=True)
	
	form_state = st.session_state.form
	
	with st.container():
		st.markdown('<div class="form-container">', unsafe_allow_html=True)
		
		col1, col2 = st.columns(2)

		with col1:
			st.markdown("### 👤 Personal Information")
			gender = st.selectbox("Gender", ["Male", "Female"], 
								index=0 if form_state.get("Gender", "Male") == "Male" else 1,
								help="Select your gender")
			married = st.selectbox("Married", ["No", "Yes"], 
							 index=1 if form_state.get("Married", "No") == "Yes" else 0,
							 help="Are you currently married?")
			education = st.selectbox("Education", ["Not Graduate", "Graduate"], 
							   index=1 if form_state.get("Education", "Graduate") == "Graduate" else 0,
							   help="Select your education level")
			self_emp = st.selectbox("Self Employed", ["No", "Yes"], 
							  index=1 if form_state.get("Self_Employed", "No") == "Yes" else 0,
							  help="Are you self-employed?")

		with col2:
			st.markdown("### 🏠 Property & Dependents")
			property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"], 
							   index=["Rural", "Semiurban", "Urban"].index(form_state.get("Property_Area", "Urban")),
							   help="Select the area where your property is located")
			credit_history = st.radio("Credit History", [0, 1], 
								index=1 if int(form_state.get("Credit_History", 1)) == 1 else 0,
								format_func=lambda x: "Good Credit History" if x == 1 else "Poor Credit History",
								help="Do you have a good credit history?")
			dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"], 
								index=["0", "1", "2", "3+"].index(str(form_state.get("Dependents", "0"))),
								help="Number of dependents")

		st.markdown("### 💰 Financial Information")
		c1, c2, c3 = st.columns(3)
		with c1:
			app_income = st.number_input("Applicant Income (₹)", min_value=0, max_value=1000000, 
								   value=int(form_state.get("ApplicantIncome", 5000)), step=500,
								   help="Your monthly income in rupees")
		with c2:
			coapp_income = st.number_input("Co-Applicant Income (₹)", min_value=0, max_value=1000000, 
								 value=int(form_state.get("CoapplicantIncome", 0)), step=500,
								 help="Co-applicant's monthly income in rupees")
		with c3:
			loan_amount = st.number_input("Loan Amount (₹)", min_value=0, max_value=1000000, 
								value=int(form_state.get("LoanAmount", 100)), step=10,
								help="Amount you want to borrow")

		loan_term = st.slider("Loan Term (months)", min_value=12, max_value=480, 
						   value=int(form_state.get("Loan_Amount_Term", 360)), step=12,
						   help="Duration of the loan in months")

		st.markdown('</div>', unsafe_allow_html=True)

		# Display form errors if any
		if st.session_state.form_errors:
			for field, error in st.session_state.form_errors.items():
				st.error(f"❌ {field}: {error}")

		col_back, col_submit = st.columns(2)
		with col_back:
			if st.button("⬅️ Back to Home", use_container_width=True, type="secondary"):
				st.session_state.step = 1
				st.session_state.form_errors = {}
				st.rerun()
		with col_submit:
			if st.button("Submit Application ➡️", use_container_width=True, type="primary"):
				form_data = {
					"Gender": gender,
					"Married": married,
					"Education": education,
					"Self_Employed": self_emp,
					"Property_Area": property_area,
					"Credit_History": int(credit_history),
					"Dependents": dependents,
					"ApplicantIncome": app_income,
					"CoapplicantIncome": coapp_income,
					"LoanAmount": loan_amount,
					"Loan_Amount_Term": loan_term,
				}
				
				# Validate form
				errors = validate_form(form_data)
				if errors:
					st.session_state.form_errors = errors
					st.rerun()
				else:
					st.session_state.form = form_data
					st.session_state.form_errors = {}
					st.session_state.step = 3
					st.rerun()

# -------------------------
# Step 3: Result Page
# -------------------------
def result_page():
	st.markdown('<h2 class="step-header">🎯 Step 3: Loan Decision</h2>', unsafe_allow_html=True)
	
	user = st.session_state.get("form", {})
	if not user:
		st.warning("⚠️ No application data found. Please go back and fill the form.")
		return

	# If model is unavailable, use rule-based fallback
	if (model is None) or (not SKLEARN_AVAILABLE):
		credit_score = user.get('Credit_History', 0)
		income = user.get('ApplicantIncome', 0) + user.get('CoapplicantIncome', 0)
		loan_amount = user.get('LoanAmount', 0)
		if credit_score == 1 and income > loan_amount * 0.1:
			pred = 1
			pred_proba = [0.3, 0.7]
		else:
			pred = 0
			pred_proba = [0.7, 0.3]
	else:
		try:
			# Convert user input to DataFrame
			input_df = pd.DataFrame([user])

			# Predict with ML model with error handling
			try:
				pred = model.predict(input_df)[0]
				pred_proba = model.predict_proba(input_df)[0]
			except AttributeError as e:
				if "_fit_dtype" in str(e):
					# Handle sklearn version compatibility issue
					st.warning("⚠️ Model compatibility issue detected. Using fallback prediction method...")
					credit_score = user.get('Credit_History', 0)
					income = user.get('ApplicantIncome', 0) + user.get('CoapplicantIncome', 0)
					loan_amount = user.get('LoanAmount', 0)
					if credit_score == 1 and income > loan_amount * 0.1:
						pred = 1
						pred_proba = [0.3, 0.7]
					else:
						pred = 0
						pred_proba = [0.7, 0.3]
				else:
					raise e
		except Exception as e:
			st.error(f"❌ Error processing your application: {str(e)}")
			st.info("Please try again or contact support if the issue persists.")
			return
	
	status = "Approved ✅" if pred == 1 else "Rejected ❌"
	confidence = max(pred_proba) * 100

	# Display result with enhanced UI
	if pred == 1:
		st.markdown(f"""
		<div class="success-card">
			<h2>🎉 Congratulations!</h2>
			<h3>Your Loan Application has been {status}</h3>
			<p>Confidence Level: {confidence:.1f}%</p>
		</div>
		""", unsafe_allow_html=True)
	else:
		st.markdown(f"""
		<div class="error-card">
			<h2>😔 We're Sorry</h2>
			<h3>Your Loan Application has been {status}</h3>
			<p>Confidence Level: {confidence:.1f}%</p>
			<p>Please contact our support team for more information about improving your application.</p>
		</div>
		""", unsafe_allow_html=True)

	# Show detailed analysis
	with st.expander("🔍 View Application Details", expanded=True):
		col1, col2 = st.columns(2)
		
		with col1:
			st.markdown("### Personal Information")
			st.write(f"**Gender:** {user['Gender']}")
			st.write(f"**Married:** {user['Married']}")
			st.write(f"**Education:** {user['Education']}")
			st.write(f"**Self Employed:** {user['Self_Employed']}")
			st.write(f"**Dependents:** {user['Dependents']}")
		
		with col2:
			st.markdown("### Financial Information")
			st.write(f"**Applicant Income:** ₹{user['ApplicantIncome']:,}")
			st.write(f"**Co-Applicant Income:** ₹{user['CoapplicantIncome']:,}")
			st.write(f"**Total Income:** ₹{user['ApplicantIncome'] + user['CoapplicantIncome']:,}")
			st.write(f"**Loan Amount:** ₹{user['LoanAmount']:,}")
			st.write(f"**Loan Term:** {user['Loan_Amount_Term']} months")
			st.write(f"**Property Area:** {user['Property_Area']}")
			st.write(f"**Credit History:** {'Good' if user['Credit_History'] == 1 else 'Poor'}")

	# Show probability breakdown
	with st.expander("📊 Probability Analysis"):
		prob_df = pd.DataFrame({
			'Outcome': ['Rejected', 'Approved'],
			'Probability': pred_proba
		})
		
		fig = px.bar(prob_df, x='Outcome', y='Probability', 
					title="Loan Approval Probability",
					color='Outcome',
					color_discrete_map={'Approved': '#4CAF50', 'Rejected': '#f44336'})
		fig.update_layout(yaxis_title="Probability", xaxis_title="Outcome")
		st.plotly_chart(fig, use_container_width=True)

	col_back, col_restart = st.columns(2)
	with col_back:
		if st.button("⬅️ Back to Application", use_container_width=True, type="secondary"):
			st.session_state.step = 2
			st.rerun()
	with col_restart:
		if st.button("🔄 Start New Application", use_container_width=True, type="primary"):
			st.session_state.step = 1
			st.session_state.form = {}
			st.session_state.form_errors = {}
			st.rerun()

# -------------------------
# Plots Page
# -------------------------
def plots_page():
	st.markdown('<h1 class="main-header">📊 Loan Data Analysis Dashboard</h1>', unsafe_allow_html=True)
	st.markdown("---")
	
	# Load data with error handling
	try:
		df = pd.read_csv("loan_sanction_train.csv")
	except FileNotFoundError:
		st.error("❌ Data file not found. Please ensure 'loan_sanction_train.csv' is in the root directory.")
		return
	except Exception as e:
		st.error(f"❌ Error loading data: {str(e)}")
		return
	
	# Data preprocessing
	df_clean = df.copy()
	df_clean['Loan_Status'] = df_clean['Loan_Status'].map({'Y': 'Approved', 'N': 'Rejected'})
	df_clean['Total_Income'] = df_clean['ApplicantIncome'] + df_clean['CoapplicantIncome']
	
	# Sidebar filters
	st.sidebar.markdown("### 🔍 Filters")
	
	# Gender filter
	gender_options = ['All'] + list(df_clean['Gender'].unique())
	selected_gender = st.sidebar.selectbox("Select Gender", gender_options)
	
	# Education filter
	education_options = ['All'] + list(df_clean['Education'].unique())
	selected_education = st.sidebar.selectbox("Select Education", education_options)
	
	# Property Area filter
	property_options = ['All'] + list(df_clean['Property_Area'].unique())
	selected_property = st.sidebar.selectbox("Select Property Area", property_options)
	
	# Apply filters
	filtered_df = df_clean.copy()
	if selected_gender != 'All':
		filtered_df = filtered_df[filtered_df['Gender'] == selected_gender]
	if selected_education != 'All':
		filtered_df = filtered_df[filtered_df['Education'] == selected_education]
	if selected_property != 'All':
		filtered_df = filtered_df[filtered_df['Property_Area'] == selected_property]
	
	# Main content with enhanced metrics
	col1, col2, col3, col4 = st.columns(4)
	
	with col1:
		st.markdown(f"""
		<div class="metric-card">
			<h3>Total Applications</h3>
			<h2>{len(filtered_df):,}</h2>
		</div>
		""", unsafe_allow_html=True)
	
	with col2:
		approval_rate = (filtered_df['Loan_Status'] == 'Approved').mean() * 100
		st.markdown(f"""
		<div class="metric-card">
			<h3>Approval Rate</h3>
			<h2>{approval_rate:.1f}%</h2>
		</div>
		""", unsafe_allow_html=True)
	
	with col3:
		avg_loan = filtered_df['LoanAmount'].mean()
		st.markdown(f"""
		<div class="metric-card">
			<h3>Avg Loan Amount</h3>
			<h2>₹{avg_loan:,.0f}</h2>
		</div>
		""", unsafe_allow_html=True)
	
	with col4:
		avg_income = filtered_df['Total_Income'].mean()
		st.markdown(f"""
		<div class="metric-card">
			<h3>Avg Total Income</h3>
			<h2>₹{avg_income:,.0f}</h2>
		</div>
		""", unsafe_allow_html=True)
	
	st.markdown("---")
	
	# Create tabs for different types of analysis
	tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "💰 Financial Analysis", "👥 Demographics", "🏠 Property Analysis"])
	
	with tab1:
		st.subheader("Loan Approval Overview")
		
		col1, col2 = st.columns(2)
		
		with col1:
			# Loan status distribution
			status_counts = filtered_df['Loan_Status'].value_counts()
			fig_status = px.pie(
				values=status_counts.values, 
				names=status_counts.index,
				title="Loan Approval Distribution",
				color_discrete_map={'Approved': '#4CAF50', 'Rejected': '#f44336'}
			)
			fig_status.update_traces(textposition='inside', textinfo='percent+label')
			fig_status.update_layout(showlegend=True)
			st.plotly_chart(fig_status, use_container_width=True)
		
		with col2:
			# Credit History vs Approval
			credit_approval = pd.crosstab(filtered_df['Credit_History'], filtered_df['Loan_Status'])
			fig_credit = px.bar(
				credit_approval, 
				title="Credit History vs Loan Approval",
				labels={'value': 'Count', 'index': 'Credit History'},
				color_discrete_map={'Approved': '#4CAF50', 'Rejected': '#f44336'}
			)
			fig_credit.update_layout(xaxis_title="Credit History", yaxis_title="Number of Applications")
			st.plotly_chart(fig_credit, use_container_width=True)
	
	with tab2:
		st.subheader("Financial Analysis")
		
		col1, col2 = st.columns(2)
		
		with col1:
			# Income vs Loan Amount scatter
			fig_scatter = px.scatter(
				filtered_df, 
				x='Total_Income', 
				y='LoanAmount',
				color='Loan_Status',
				title="Total Income vs Loan Amount",
				labels={'Total_Income': 'Total Income (₹)', 'LoanAmount': 'Loan Amount (₹)'},
				color_discrete_map={'Approved': '#4CAF50', 'Rejected': '#f44336'}
			)
			st.plotly_chart(fig_scatter, use_container_width=True)
		
		with col2:
			# Loan amount distribution by status
			fig_hist = px.histogram(
				filtered_df, 
				x='LoanAmount', 
				color='Loan_Status',
				title="Loan Amount Distribution",
				labels={'LoanAmount': 'Loan Amount (₹)', 'count': 'Frequency'},
				color_discrete_map={'Approved': '#4CAF50', 'Rejected': '#f44336'},
				nbins=20
			)
			st.plotly_chart(fig_hist, use_container_width=True)
	
	with tab3:
		st.subheader("Demographic Analysis")
		
		col1, col2 = st.columns(2)
		
		with col1:
			# Gender analysis
			gender_approval = pd.crosstab(filtered_df['Gender'], filtered_df['Loan_Status'])
			fig_gender = px.bar(
				gender_approval, 
				title="Loan Approval by Gender",
				labels={'value': 'Count', 'index': 'Gender'},
				color_discrete_map={'Approved': '#4CAF50', 'Rejected': '#f44336'}
			)
			st.plotly_chart(fig_gender, use_container_width=True)
		
		with col2:
			# Education analysis
			education_approval = pd.crosstab(filtered_df['Education'], filtered_df['Loan_Status'])
			fig_education = px.bar(
				education_approval, 
				title="Loan Approval by Education",
				labels={'value': 'Count', 'index': 'Education'},
				color_discrete_map={'Approved': '#4CAF50', 'Rejected': '#f44336'}
			)
			st.plotly_chart(fig_education, use_container_width=True)
	
	with tab4:
		st.subheader("Property Area Analysis")
		
		col1, col2 = st.columns(2)
		
		with col1:
			# Property area analysis
			property_approval = pd.crosstab(filtered_df['Property_Area'], filtered_df['Loan_Status'])
			fig_property = px.bar(
				property_approval, 
				title="Loan Approval by Property Area",
				labels={'value': 'Count', 'index': 'Property Area'},
				color_discrete_map={'Approved': '#4CAF50', 'Rejected': '#f44336'}
			)
			st.plotly_chart(fig_property, use_container_width=True)
		
		with col2:
			# Self-employed analysis
			self_emp_approval = pd.crosstab(filtered_df['Self_Employed'], filtered_df['Loan_Status'])
			fig_self_emp = px.bar(
				self_emp_approval, 
				title="Loan Approval by Employment Status",
				labels={'value': 'Count', 'index': 'Self Employed'},
				color_discrete_map={'Approved': '#4CAF50', 'Rejected': '#f44336'}
			)
			st.plotly_chart(fig_self_emp, use_container_width=True)
	
	# Back to main app button
	st.markdown("---")
	col1, col2, col3 = st.columns([1, 2, 1])
	with col2:
		if st.button("🏠 Back to Main App", use_container_width=True, type="primary"):
			st.session_state.show_plots = False
			st.rerun()

# -------------------------
# Navigation (Sidebar)
# -------------------------
def navigation():
	st.sidebar.markdown("---")
	st.sidebar.markdown("### 📊 Data Analysis")
	if st.sidebar.button("📈 View Detailed Plots", use_container_width=True):
		st.session_state.show_plots = True
		st.rerun()

# -------------------------
# Main App
# -------------------------
def main():
	init_state()
	
	# If sklearn not available, inform but continue with fallback
	# if not SKLEARN_AVAILABLE:
	# 	st.warning("scikit-learn/SciPy not available in this Python environment. Using rule-based fallback model.")
	
	# Check if plots should be shown
	if st.session_state.show_plots:
		plots_page()
	else:
		# Progress indicator
		progress_text = f"Step {st.session_state.step} of 3"
		progress_value = (st.session_state.step - 1) / 2
		st.progress(progress_value, text=progress_text)
		
		navigation()

		if st.session_state.step == 1:
			start_page()
		elif st.session_state.step == 2:
			questions_page()
		else:
			result_page()

if __name__ == "__main__":
	main()
