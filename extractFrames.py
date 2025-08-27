import cv2
import os

def extract_frames(video_path, output_dir, every_n_frames=5):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0

    os.makedirs(output_dir, exist_ok=True)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % every_n_frames == 0:
            filename = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
            cv2.imwrite(filename, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"✅ {saved_count} frames saved in {output_dir}")


def process_all_videos(input_folder, output_base_folder, every_n_frames=5):
    for filename in os.listdir(input_folder):
        if filename.endswith(".mp4") or filename.endswith(".avi") or filename.endswith(".mov"):
            video_path = os.path.join(input_folder, filename)
            video_name = os.path.splitext(filename)[0]
            output_dir = os.path.join(output_base_folder, video_name)
            extract_frames(video_path, output_dir, every_n_frames)


# === CONFIG ===
input_folder = "normal"                  # Folder containing 950 videos
output_base_folder = "frames/normal"     # Where frames will be saved
every_n_frames = 5                       # Change as needed

# Run the batch processing
process_all_videos(input_folder, output_base_folder, every_n_frames)