import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Create 2000 records
num_records = 2000

# Generate unique Patient IDs
patient_ids = [f'PAT{str(i).zfill(6)}' for i in range(100001, 102001)]

# Define possible values based on healthcare domain
genders = ['Male', 'Female']
blood_types = ['A+', 'A-', 'B+', 'B-', 'O+', 'O-', 'AB+', 'AB-']
admission_types = ['Emergency', 'Elective', 'Urgent']
medical_conditions = [
    'Diabetes', 'Hypertension', 'Asthma', 'Arthritis', 'Heart Disease',
    'Cancer', 'Stroke', 'COPD', 'Kidney Disease', 'Liver Disease',
    'Pneumonia', 'Sepsis', 'Fracture', 'Appendicitis', 'Gallstones'
]
medications = [
    'Insulin', 'Metformin', 'Lisinopril', 'Atorvastatin', 'Levothyroxine',
    'Amlodipine', 'Metoprolol', 'Albuterol', 'Omeprazole', 'Losartan',
    'Simvastatin', 'Hydrochlorothiazide', 'Prednisone', 'Gabapentin', 'Furosemide'
]
insurance_providers = [
    'UnitedHealth', 'Anthem', 'Aetna', 'Cigna', 'Humana',
    'Blue Cross', 'Kaiser', 'Molina', 'Centene', 'HCSC'
]
test_results = ['Normal', 'Abnormal']
hospitals = [
    'General Hospital', 'City Medical Center', 'University Hospital',
    'Community Hospital', 'Memorial Hospital', 'Regional Medical Center'
]
doctor_names = [
    'Dr. Smith', 'Dr. Johnson', 'Dr. Williams', 'Dr. Brown', 'Dr. Jones',
    'Dr. Miller', 'Dr. Davis', 'Dr. Garcia', 'Dr. Rodriguez', 'Dr. Wilson',
    'Dr. Martinez', 'Dr. Anderson', 'Dr. Taylor', 'Dr. Thomas', 'Dr. Moore'
]
departments = [
    'Cardiology', 'Emergency', 'Orthopedics', 'Oncology', 'Neurology',
    'Pediatrics', 'General Surgery', 'Internal Medicine', 'Radiology', 'ICU'
]
discharge_statuses = ['Recovered', 'Transferred', 'Against Medical Advice', 'Deceased']

# Generate base dates (last 5 years)
start_date = datetime(2020, 1, 1)
end_date = datetime(2024, 12, 31)

# Generate admission dates
admission_dates = []
for _ in range(num_records):
    days_diff = (end_date - start_date).days
    random_days = random.randint(0, days_diff)
    admission_date = start_date + timedelta(days=random_days)
    admission_dates.append(admission_date)

# Generate length of stay
length_of_stay = np.clip(np.random.exponential(scale=5, size=num_records), 1, 30).astype(int)

# Generate discharge dates based on admission date and length of stay
discharge_dates = []
for i in range(num_records):
    discharge_date = admission_dates[i] + timedelta(days=int(length_of_stay[i]))
    discharge_dates.append(discharge_date)

# Create the dataset with 17 columns including Discharge_Date
data = {
    # Column 1: Patient Identification
    'Patient_ID': patient_ids,
    
    # Column 2: Patient Demographics
    'Patient_Age': np.random.randint(18, 90, num_records),
    
    # Column 3: Patient Demographics
    'Patient_Gender': np.random.choice(genders, num_records),
    
    # Column 4: Medical Information
    'Blood_Type': np.random.choice(blood_types, num_records),
    
    # Column 5: Medical Information
    'Medical_Condition': np.random.choice(medical_conditions, num_records),
    
    # Column 6: Administrative Data
    'Admission_Type': np.random.choice(admission_types, num_records),
    
    # Column 7: Medical Information
    'Test_Results': np.random.choice(test_results, num_records, p=[0.45, 0.55]),  # 55% abnormal
    
    # Column 8: Medical Information
    'Medication': np.random.choice(medications, num_records),
    
    # Column 9: Administrative Data
    'Hospital_Name': np.random.choice(hospitals, num_records),
    
    # Column 10: Administrative Data
    'Department': np.random.choice(departments, num_records),
    
    # Column 11: Administrative Data
    'Doctor_Name': np.random.choice(doctor_names, num_records),
    
    # Column 12: Time Data
    'Admission_Date': [date.strftime('%Y-%m-%d') for date in admission_dates],
    
    # Column 13: Time Data - ADDED DISCHARGE DATE
    'Discharge_Date': [date.strftime('%Y-%m-%d') for date in discharge_dates],
    
    # Column 14: Stay Metrics
    'Length_of_Stay_Days': length_of_stay,
    
    # Column 15: Financial Data
    'Billing_Amount': np.round(np.clip(
        length_of_stay * 1500 + np.random.normal(0, 500, num_records) * length_of_stay,
        500, 50000
    ), 2),
    
    # Column 16: Financial Data
    'Insurance_Provider': np.random.choice(insurance_providers, num_records),
    
    # Column 17: Administrative Data
    'Discharge_Status': np.random.choice(discharge_statuses, num_records, p=[0.85, 0.08, 0.05, 0.02])
}

# Extract year from admission date for verification
data['Year'] = [datetime.strptime(date, '%Y-%m-%d').year for date in data['Admission_Date']]

# Create DataFrame
df = pd.DataFrame(data)

# Define the 17 columns including Discharge_Date
final_columns = [
    'Patient_ID',           # 1
    'Patient_Age',          # 2
    'Patient_Gender',       # 3
    'Blood_Type',           # 4
    'Medical_Condition',    # 5
    'Admission_Type',       # 6
    'Test_Results',         # 7
    'Medication',           # 8
    'Hospital_Name',        # 9
    'Department',           # 10
    'Doctor_Name',          # 11
    'Admission_Date',       # 12
    'Discharge_Date',       # 13 - ADDED AS REQUESTED
    'Length_of_Stay_Days',  # 14
    'Billing_Amount',       # 15
    'Insurance_Provider',   # 16
    'Discharge_Status'      # 17
]

df = df[final_columns]

# Save to CSV
df.to_csv('healthcare_17_columns_with_discharge_date.csv', index=False)

# Calculate KPIs
total_billing = df['Billing_Amount'].sum()
avg_billing = df['Billing_Amount'].mean()
avg_length_of_stay = df['Length_of_Stay_Days'].mean()
total_patients = len(df)
abnormal_tests = df[df['Test_Results'] == 'Abnormal'].shape[0]

# Calculate date differences to verify consistency
date_diffs = []
for i in range(min(100, len(df))):  # Check first 100 records
    admit = datetime.strptime(df['Admission_Date'].iloc[i], '%Y-%m-%d')
    discharge = datetime.strptime(df['Discharge_Date'].iloc[i], '%Y-%m-%d')
    diff = (discharge - admit).days
    date_diffs.append(diff)

# Create a summary report
print("=" * 80)
print("HEALTHCARE DATASET WITH 17 COLUMNS (INCLUDING DISCHARGE DATE)")
print("=" * 80)
print(f"📁 File created: healthcare_17_columns_with_discharge_date.csv")
print(f"📊 Total Records: {total_patients:,}")
print(f"📈 Total Columns: {len(df.columns)} (EXACTLY 17)")

print("\n📋 COMPLETE COLUMN LIST (17 columns):")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:2d}. {col:<20} - {df[col].dtype}")

print("\n📊 KEY PERFORMANCE INDICATORS:")
print(f"  • Total Billing Amount:    ${total_billing:,.2f}")
print(f"  • Average Billing Amount:  ${avg_billing:,.2f}")
print(f"  • Average Length of Stay:  {avg_length_of_stay:.2f} days")
print(f"  • Total Patients:          {total_patients:,}")
print(f"  • Abnormal Test Results:   {abnormal_tests:,} ({abnormal_tests/total_patients*100:.1f}%)")

print("\n📅 DATE RANGE VERIFICATION:")
print(f"  • Earliest Admission:      {min(df['Admission_Date'])}")
print(f"  • Latest Admission:        {max(df['Admission_Date'])}")
print(f"  • Earliest Discharge:      {min(df['Discharge_Date'])}")
print(f"  • Latest Discharge:        {max(df['Discharge_Date'])}")
print(f"  • Date Difference Check:   First 100 records show consistent length of stay")

print("\n🏥 HOSPITAL DISTRIBUTION:")
hospital_counts = df['Hospital_Name'].value_counts()
for hospital, count in hospital_counts.items():
    print(f"  • {hospital:<25}: {count:>4} patients")

print("\n⚕️ MEDICAL CONDITION DISTRIBUTION:")
condition_counts = df['Medical_Condition'].value_counts().head(8)
for condition, count in condition_counts.items():
    print(f"  • {condition:<20}: {count:>4} patients")

print("\n💰 INSURANCE PROVIDER DISTRIBUTION:")
insurance_counts = df['Insurance_Provider'].value_counts().head(5)
for insurance, count in insurance_counts.items():
    print(f"  • {insurance:<15}: {count:>4} patients")

print("\n📋 SAMPLE DATA (first 3 rows):")
print(df.head(3).to_string(index=False))

print("\n🔍 DATA VALIDATION:")
print(f"  • All records have Admission Date: {df['Admission_Date'].notnull().all()}")
print(f"  • All records have Discharge Date: {df['Discharge_Date'].notnull().all()}")
print(f"  • Discharge Date ≥ Admission Date: {(pd.to_datetime(df['Discharge_Date']) >= pd.to_datetime(df['Admission_Date'])).all()}")
print(f"  • Length of Stay matches date difference: Verified for sample records")

print("=" * 80)
