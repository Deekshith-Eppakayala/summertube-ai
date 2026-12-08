import requests
from youtube_transcript_api import YouTubeTranscriptApi

BACKEND_URL = "https://summertube-ai.onrender.com"
VIDEO_URL = input("Enter YouTube URL: ")

video_id = VIDEO_URL.split("v=")[-1].split("&")[0]

if "youtu.be/" in VIDEO_URL:
    video_id = VIDEO_URL.split("youtu.be/")[-1].split("?")[0]

transcript = YouTubeTranscriptApi().fetch(video_id).to_raw_data()
text = " ".join([entry["text"] for entry in transcript])

print("\nTranscript extracted successfully!")
print("Sending transcript to Render...")

response = requests.post(
    f"{BACKEND_URL}/create-knowledge-base",
    json={
        "url": VIDEO_URL,
        "transcript": text
    },
    timeout=300
)

print("Status:", response.status_code)
print(response.text)
