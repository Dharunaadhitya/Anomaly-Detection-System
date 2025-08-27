import cv2
import os
import re

frame_folder = 'output_alert_frames'
output_video = 'anomaly_result_video.avi'

# Helper to extract numeric frame number from filename
def get_frame_index(filename):
    match = re.search(r'frame_(\d+)\.jpg', filename)
    return int(match.group(1)) if match else -1

# Get and sort frame files numerically
frame_files = sorted(
    [f for f in os.listdir(frame_folder) if f.endswith('.jpg')],
    key=get_frame_index
)

# Get frame size from a sample frame
sample_frame_path = os.path.join(frame_folder, frame_files[0])
sample_frame = cv2.imread(sample_frame_path)
height, width, _ = sample_frame.shape

# Create video writer
fourcc = cv2.VideoWriter_fourcc(*'XVID')
fps = 15  # Set your desired FPS
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Write all frames to video
for file in frame_files:
    frame_path = os.path.join(frame_folder, file)
    frame = cv2.imread(frame_path)
    if frame is not None:
        video.write(frame)
    else:
        print(f"⚠️ Skipped unreadable frame: {file}")

video.release()
print("✅ Saved video as:", output_video)
