# 🚀 Predictive Biosignal Anomaly & Burnout Detector

## Overview
The Predictive Biosignal Anomaly & Burnout Detector is an end-to-end machine learning pipeline designed to flag early signs of physical overtraining and acute fatigue. By analyzing daily biometric trends, the system establishes a unique physiological baseline and identifies multi-dimensional anomalies that signal impending burnout before physical regression occurs.

Traditional digital health tracking relies on passive data collection. This project shifts the paradigm to **proactive wellness management** by utilizing unsupervised machine learning to provide early, actionable warnings for lifestyle and training interventions.

## 🧠 Key Features
* **Synthetic Time-Series Generation:** Simulates 180 days of realistic human biometric data, including injected high-strain "burnout" periods.
* **Domain-Specific Feature Engineering:** Calculates advanced sports science metrics, including 7-day/21-day rolling baselines and the **Acute-to-Chronic Workload Ratio (ACWR)**.
* **Unsupervised Anomaly Detection:** Implements an **Isolation Forest** algorithm to automatically flag the top 5% of severe, multi-dimensional physiological deviations.
* **Explainable AI (XAI):** Translates complex algorithmic flags into human-readable alerts (e.g., *"Training load spiking (ACWR: 1.45) | Nervous system suppressed"*).
* **Interactive Dashboard:** Deploys a fully functional web application using Streamlit and Plotly to visualize biometric trends and critical burnout alerts.

## 🛠️ Tech Stack
* **Language:** Python
* **Data Processing & Engineering:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (Isolation Forest, StandardScaler)
* **Visualization:** Plotly Graph Objects
* **Deployment & UI:** Streamlit

## 📂 Project Structure
\`\`\`text
Predictive_Burnout_Detector/
│
├── app.py                           # The main Streamlit application script
├── final_burnout_dataset.csv        # Engineered dataset with ML predictions and XAI explanations
├── Burnout_Detector_Lab.ipynb       # Jupyter Notebook containing Week 1-4 data generation and ML training
├── requirements.txt                 # Python dependencies required to run the app
└── README.md                        # Project documentation
\`\`\`

## 💻 Installation & Usage (Local Run)

1. **Clone the repository** (or download the project folder):
   \`\`\`bash
   git clone https://github.com/yourusername/Predictive_Burnout_Detector.git
   cd Predictive_Burnout_Detector
   \`\`\`

2. **Install the required dependencies:**
   It is recommended to use a virtual environment.
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`

3. **Launch the application:**
   \`\`\`bash
   streamlit run app.py
   \`\`\`

4. **View the Dashboard:**
   Open your web browser and navigate to \`http://localhost:8501\` to interact with the project.

## 👨‍💻 Author
**Shashank S Moudgalya** *Developed as an applied project bridging the gap between passive operational tracking and advanced, predictive data science.*