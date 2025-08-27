import cv2
import os
from reconstructionError import anomaly_indices

# === Configuration ===
frames_folder = 'frames/anomaly_01'             # folder containing original frames
output_folder = 'output_alert_frames'      # where to save annotated frames
os.makedirs(output_folder, exist_ok=True)

# Example: [ 93 134 138 278 291 ... ]
anomalies = anomaly_indices

for i in range(len(os.listdir(frames_folder))):
    filename = f"frame_{str(i).zfill(4)}.jpg"
    frame_path = os.path.join(frames_folder, filename)
    
    # Read frame
    frame = cv2.imread(frame_path)
    if frame is None:
        print(f"⚠️ Skipped missing frame: {filename}")
        continue

    # Overlay alert if it's an anomaly
    if i in anomalies:
        cv2.putText(frame, "!! ANOMALY DETECTED !!", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    # Save to output folder
    output_path = os.path.join(output_folder, filename)
    cv2.imwrite(output_path, frame)

print("✅ Annotated frames saved in:", output_folder)


