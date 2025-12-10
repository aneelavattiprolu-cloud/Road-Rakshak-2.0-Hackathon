import streamlit as st
import os
import json
import pandas as pd
from google import genai
from google.genai import types

# ----------------------------------------------------------------------
# --- CRITICAL CONFIGURATION: DATASET FILENAME (Must exist in the folder) ---
DATASET_FILENAME = "real_world_accidents.csv" 
# ----------------------------------------------------------------------


# --- Core Functions ---

def initialize_client():
    """Initializes the Gemini client."""
    try:
        # Client automatically loads the GEMINI_API_KEY from environment variables
        return genai.Client() 
    except Exception as e:
        # This error is now caught and displayed in Streamlit if the key is missing
        st.error("⚠️ SETUP ERROR: Could not initialize Gemini Client. Please ensure your GEMINI_API_KEY is correctly set.")
        return None

def analyze_accident_data(file_path: str):
    """Performs Module 2 Data Analytics."""
    if not os.path.exists(file_path):
        st.error(f"Data file not found at: {file_path}")
        return {"error": "Data file not found."}

    df = pd.read_csv(file_path)

    # 1. Location Hotspots
    hotspot_location = df['Location'].value_counts().idxmax()
    hotspot_count = df['Location'].value_counts().max()
    
    # 2. Most Common Cause
    common_cause = df['Cause'].value_counts().idxmax()
    
    # 3. Time-of-Day Analysis
    def categorize_time(time_str):
        try:
            hour = int(time_str.split(':')[0])
        except ValueError:
            return 'Unknown'
        return 'Day (06:00-18:00)' if 6 <= hour < 18 else 'Night (18:00-06:00)'

    df['Time_Category'] = df['Time'].apply(categorize_time)
    time_counts = df['Time_Category'].value_counts()
    most_dangerous_time = time_counts.idxmax()
    
    findings = f"""
    - Total Records Analyzed: {len(df)}
    - Location Hotspot: {hotspot_location} (Count: {hotspot_count})
    - Most Common Cause: {common_cause}
    - Most Dangerous Time: {most_dangerous_time} (Count: {time_counts.max()})
    """
    
    # Use Gemini to summarize the findings
    client = initialize_client()
    if not client: return {"error": "Client not initialized."}
    
    prompt_text = f"You are an expert data analyst. Summarize the key insights from the following raw data findings:\n{findings}"
    response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt_text)
    
    return response.text.strip()


def analyze_road_hazard(client, uploaded_file):
    """Performs Module 1 Visual Intelligence."""
    
    # Convert Streamlit UploadedFile to bytes and then to a Part object
    image_bytes = uploaded_file.read()
    image_file = types.Part.from_bytes(data=image_bytes, mime_type=uploaded_file.type) 

    prompt_text = (
        "You are an expert road infrastructure analysis system. Analyze the uploaded image for specific road hazards "
        "and output a single JSON object. Do not include any text outside the JSON block. "
        "\n\nRequired JSON Format (include severity score of Low/Medium/High):\n"
        "{\n"
        "  \"hazard_detected\": \"[Hazard found or 'None']\",\n"
        "  \"description\": \"[Detailed description of the defect, including its location in the image]\",\n"
        "  \"severity_score\": \"[Low/Medium/High]\"\n"
        "}"
    )
    
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=[prompt_text, image_file]
    )
    
    try:
        # The model might still wrap it in ```json blocks, so we strip them
        json_string = response.text.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(json_string)
    except json.JSONDecodeError:
        # This will now be handled gracefully in the main display loop
        return {"error": "Invalid JSON response", "raw_output": response.text}


def generate_integrated_report(client, hazard_data, location, data_insights):
    """Performs Module 5 Integration and Civic Reporting."""
    
    hazard_type = hazard_data.get("hazard_detected", "N/A")
    description = hazard_data.get("description", "N/A")
    severity = hazard_data.get("severity_score", "N/A")

    prompt_text = f"""
    You are Project Road Rakshak 2.0, drafting a formal, integrated civic report for the Municipal Commissioner.
    
    Draft an URGENT and PROFESSIONAL complaint letter using ALL the provided data:

    1. VISUAL FINDING (Module 1):
        - Hazard Type: {hazard_type}
        - Location: {location}
        - Severity: {severity}
        - Detailed Description: {description}

    2. HISTORICAL DATA INSIGHTS (Module 2):
        - Historical Summary: {data_insights}

    The letter must start with a subject line and the salutation. The body must clearly state the visual problem AND reference the historical data to emphasize the location's high-risk status. Output ONLY the text of the letter.
    """
    
    response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt_text)
    return response.text.strip()


# ----------------------------------------------------------------------
# --- STREAMLIT INTERFACE SETUP ---

st.set_page_config(page_title="Project Road Rakshak 2.0", layout="wide")
st.title("🚧 Project Road Rakshak 2.0: AI Road Hazard Reporting")
st.markdown("### Integrated Visual Intelligence & Data Analytics for Civic Action")

# Global variables to store results across the script run
if 'final_report' not in st.session_state:
    st.session_state.final_report = None
if 'report_generated' not in st.session_state:
    st.session_state.report_generated = False
if 'hazard_report_data' not in st.session_state:
    st.session_state.hazard_report_data = None
if 'data_insights_text' not in st.session_state:
    st.session_state.data_insights_text = None
if 'location_used' not in st.session_state:
    st.session_state.location_used = ""
    
client = initialize_client()

if client:
    with st.form("hazard_report_form"):
        st.header("1. Input Hazard Details")
        
        uploaded_file = st.file_uploader("Upload Image of Road Hazard (Pothole, Crack, etc.):", type=["jpg", "jpeg", "png"])
        location_input = st.text_input("Enter Hazard Location (e.g., Street name, City):", "Sector 14 Bypass, near Industrial Zone")
        
        submitted = st.form_submit_button("Generate Comprehensive Report (Modules 1, 2, & 5)")

        if submitted and uploaded_file:
            st.session_state.report_generated = False
            st.session_state.location_used = location_input
            
            st.success("Starting integrated analysis...")
            
            # --- 1. Run Module 1 (Visual Intelligence) ---
            st.subheader("2. Module 1: Visual Intelligence Report")
            with st.spinner("Analyzing image with Gemini..."):
                st.image(uploaded_file, caption='Hazard Image', use_column_width=True)
                hazard_report = analyze_road_hazard(client, uploaded_file)
                st.session_state.hazard_report_data = hazard_report
                
            if "error" not in hazard_report:
                st.json(hazard_report)
                
                # --- 2. Run Module 2 (Data Analytics) ---
                st.subheader("3. Module 2: Data Analytics & Historical Context")
                with st.spinner(f"Analyzing historical data from {DATASET_FILENAME}..."):
                    data_insights = analyze_accident_data(DATASET_FILENAME)
                    st.session_state.data_insights_text = data_insights
                    st.info(data_insights)

                # --- 3. Run Module 5 (Integration & Final Report) ---
                st.subheader("4. Final Integrated Civic Report (Module 5)")
                with st.spinner("Generating formal report using integrated data..."):
                    final_report = generate_integrated_report(client, hazard_report, location_input, data_insights)
                    st.session_state.final_report = final_report
                    st.session_state.report_generated = True
                    st.success("Report Generation Complete!")
            else:
                st.error("Failed to generate report due to Visual Intelligence error.")
                st.error(f"Raw Model Output: {hazard_report.get('raw_output', 'N/A')}")
                st.session_state.report_generated = False


# --- Display Final Output and Download Button (OUTSIDE THE FORM) ---
if st.session_state.report_generated:
    st.text_area("Final Letter to Municipal Commissioner", st.session_state.final_report, height=500)
    
    # This is the FIX: st.download_button is placed here!
    st.download_button(
        label="Download Full Report (PDF/TXT)",
        data=st.session_state.final_report,
        file_name=f"Civic_Report_{st.session_state.location_used.replace(' ', '_')}.txt",
        mime="text/plain"
    )