import os
import json
import pandas as pd
from google import genai

# ----------------------------------------------------------------------
# --- CRITICAL CONFIGURATION: DATASET AND LOCATION ---
# This links to the CSV file you just created:
DATASET_FILENAME = "real_world_accidents.csv"
# This location will be used in the final report to demonstrate an integration point:
HAZARD_LOCATION = "Sector 14 Bypass, near the Industrial Zone"
# ----------------------------------------------------------------------


# --- 2. CLIENT INITIALIZATION ---
try:
    client = genai.Client() 
except Exception as e:
    print("FATAL ERROR: API Key or Client Initialization failed.")
    exit()

# --- 3. MODULE 1 OUTPUT (Visual Intelligence) ---
# We use the successful JSON output you received earlier
HAZARD_REPORT_MODULE_1 = {
  "hazard_detected": "Potholes / Cracks in pavement",
  "description": "A large, deep pothole is prominently visible in the center of the image, partially filled with water. The surrounding asphalt pavement exhibits extensive alligator cracking and radial cracks extending from the main pothole, indicating severe structural degradation of the road surface.",
  "severity_score": "High"
}


def analyze_accident_data(file_path: str):
    """
    Analyzes the accident data using pandas and Gemini for key insights.
    (Module 2: Data Analytics)
    """
    print(f"Loading data from: {file_path}")
    if not os.path.exists(file_path):
        print(f"⚠️ FILE ERROR: Data file not found at: {file_path}")
        return {"error": "Data file not found."}

    # Load and process the data using Pandas
    df = pd.read_csv(file_path)

    # 1. Location Hotspots Analysis
    hotspot_location = df['Location'].value_counts().idxmax()
    hotspot_count = df['Location'].value_counts().max()
    
    # 2. Most Common Cause Analysis
    common_cause = df['Cause'].value_counts().idxmax()
    
    # 3. Time-of-Day Analysis (Day: 6:00 to 18:00, Night: Other)
    def categorize_time(time_str):
        try:
            hour = int(time_str.split(':')[0])
        except ValueError:
            return 'Unknown'
            
        return 'Day (06:00-18:00)' if 6 <= hour < 18 else 'Night (18:00-06:00)'

    df['Time_Category'] = df['Time'].apply(categorize_time)
    time_counts = df['Time_Category'].value_counts()
    most_dangerous_time = time_counts.idxmax()
    
    # Compile all findings into a structured summary
    findings = f"""
    Road Safety Data Analytics Findings:
    - Total Records Analyzed: {len(df)}
    - Location Hotspot: {hotspot_location} (Count: {hotspot_count})
    - Most Common Cause: {common_cause}
    - Most Dangerous Time: {most_dangerous_time} (Count: {time_counts.max()})
    """
    
    # Use Gemini to summarize the findings for the final report
    prompt_text = f"""
    You are an expert data analyst (Project Road Rakshak 2.0).
    Take the raw data analytics findings below and write a brief, professional summary of the key insights.
    Focus on the most frequent location, the primary cause, and the most dangerous time for accidents.
    
    Raw Data Findings:
    {findings}
    """
    
    # Make the API Call to Gemini
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt_text
    )
    
    return response.text.strip()


# --- 5. INTEGRATION CHALLENGE (The Final Step) ---

def integrate_and_report():
    
    # --- Module 2: Data Analysis ---
    print("--- Running Module 2 (Data Analytics) ---")
    data_insights = analyze_accident_data(DATASET_FILENAME)
    if "error" in data_insights:
        print("Integration failed: Could not perform data analysis.")
        return

    # Extract relevant data for Module 3
    hazard_type = HAZARD_REPORT_MODULE_1["hazard_detected"]
    description = HAZARD_REPORT_MODULE_1["description"]
    severity = HAZARD_REPORT_MODULE_1["severity_score"]
    
    # --- Module 5: Civic Reporting Generation ---
    print("\n--- Running Module 5 Integration & Final Report Generation ---")

    # Define the Integrated Prompt
    prompt_text = f"""
    You are Project Road Rakshak 2.0, drafting a formal, integrated civic report for the Municipal Commissioner.
    
    Draft an URGENT and PROFESSIONAL complaint letter using ALL the provided data:

    1. VISUAL FINDING (Module 1):
        - Hazard Type: {hazard_type}
        - Location: {HAZARD_LOCATION}
        - Severity: {severity}
        - Detailed Description: {description}

    2. HISTORICAL DATA INSIGHTS (Module 2):
        - Historical Summary: {data_insights}

    The letter must start with a subject line and the salutation. The body must clearly state the visual problem AND reference the historical data to emphasize the location's high-risk status (e.g., mention that this location is also a historical accident hotspot).
    """
    
    # Make the API Call to Gemini
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt_text
    )
    
    print("\n--- ✅ FINAL INTEGRATED REPORT (Module 5 Output) ---")
    print(response.text.strip())
    print("\nProject Complete: All Modules Integrated Successfully!")


# --- 6. EXECUTION START ---
if __name__ == "__main__":
    
    # Run the full integrated system
    integrate_and_report()