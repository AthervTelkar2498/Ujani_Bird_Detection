import requests
import time

print("Uploading image...")
with open("test_soaring.jpg", "rb") as f:
    up = requests.post("http://localhost:8000/api/v1/upload", files={"file": f})

if up.status_code != 200:
    print(f"Upload failed: {up.status_code}")
    exit(1)

session_id = up.json().get("session_id")
print(f"Uploaded! Session ID: {session_id}")
print("Polling for completions...")

# Poll upload status
for _ in range(15):
    time.sleep(1)
    status_res = requests.get(f"http://localhost:8000/api/v1/upload/{session_id}/status")
    if status_res.status_code == 200:
        data = status_res.json()
        status = data.get("status")
        if status == "completed":
            print("\nProcessing complete!")
            break
        elif status == "failed":
            print(f"\nProcessing failed: {data.get('error_message')}")
            exit(1)
        else:
            print(f"Status: {status}...")
else:
    print("Timeout waiting for processing")
    exit(1)

print("\Fetching recent detection...")
res = requests.get("http://localhost:8000/api/v1/detections?limit=1")
if res.status_code == 200:
    data = res.json().get("items", [])
    if data:
        d = data[0]
        print("\n--- NEWEST DETECTION ---")
        print(f"Species: {d.get('species_name', 'Unknown')}")
        print(f"Confidence: {d.get('confidence', 0):.2%}")
        print(f"Box: {d.get('bbox_x', 0)}, {d.get('bbox_y', 0)}")
        print("-" * 22)
    else:
        print("No detections found.")
