# Home Loan Approval System

A comprehensive loan approval prediction system with interactive data visualization dashboard.

## Features

### 🏦 Main Application
- **Loan Application Wizard**: Step-by-step form for loan applications
- **ML Prediction**: Real-time loan approval prediction using trained model
- **User-friendly Interface**: Clean, intuitive design with progress tracking

### 📊 Data Analysis Dashboard
- **Interactive Plots**: Comprehensive visualizations using Plotly
- **Multiple Analysis Tabs**:
  - Overview: Loan approval distribution and credit history analysis
  - Financial Analysis: Income vs loan amount relationships
  - Demographics: Gender, education, marriage status analysis
  - Property Analysis: Property area and employment status insights
  - Detailed Insights: Correlation analysis and approval rates
- **Advanced Filtering**: Filter data by gender, education, and property area
- **Real-time Metrics**: Key performance indicators and statistics

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
streamlit run app.py
```

## Usage

1. **Main App**: Navigate through the loan application wizard
2. **Plots Page**: Click "📈 View Detailed Plots" in the sidebar to access the analysis dashboard
3. **Filtering**: Use sidebar filters on the plots page to analyze specific segments

## Files Structure

- `app.py`: Main Streamlit application
- `pages/plots.py`: Interactive data visualization dashboard
- `loan_sanction_train.csv`: Training dataset
- `loan_model.pkl`: Trained ML model
- `requirements.txt`: Python dependencies


python -m streamlit run app.py

## Demonstration
https://drive.google.com/file/d/1zJ5KAYyKtqoSzWJpZdxwAcqlZUqgUnhE/view?usp=sharing
