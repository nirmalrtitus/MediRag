import requests
import json

# Test data with all 37 features
test_data = {
    "clinical_values": {
        "age": 45,
        "gender": 1,
        "bmi": 25.5,
        "systolic_bp": 120,
        "diastolic_bp": 80,
        "hgb": 14.5,
        "rbc_count": 5.0,
        "hct": 42,
        "mcv": 90,
        "mch": 30,
        "mchc": 34,
        "wbc": 7.5,
        "plt": 250,
        "ferritin": 100,
        "tibc": 300,
        "sc": 1.0,
        "egfr": 90,
        "bu": 15,
        "sod": 140,
        "pot": 4.5,
        "calcium": 9.5,
        "phosphate": 3.5,
        "sg": 1.015,
        "al": 4.0,
        "su": 0,
        "alt": 25,
        "ast": 30,
        "ggt": 35,
        "cholesterol": 200,
        "ldl": 120,
        "hdl": 50,
        "triglycerides": 150,
        "glucose": 95,
        "crp": 2.0,
        "aldosterone": 10,
        "smoking_status": 0,
        "physical_activity_level": 1
    },
    "medical_history": "Test patient with no significant history"
}

try:
    response = requests.post(
        "http://127.0.0.1:5000/predict",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status Code: {response.status_code}\n")
    
    if response.status_code == 200:
        result = response.json()
        print("="*60)
        print("PREDICTIONS:")
        print("="*60)
        for disease, risk in result['predictions'].items():
            print(f"  {disease}: {risk}")
        
        print("\n" + "="*60)
        print("SHAP FEATURE IMPORTANCE:")
        print("="*60)
        print(result['shap_summary'])
        
        print("\n" + "="*60)
        print("EXPLANATION:")
        print("="*60)
        print(result['explanation'][:500] + "..." if len(result['explanation']) > 500 else result['explanation'])
    else:
        print(f"Error Response:")
        print(json.dumps(response.json(), indent=2))
    
except Exception as e:
    print(f"Error: {e}")
    if 'response' in locals():
        print(f"\nResponse text: {response.text}")
