import subprocess
import sys
from pathlib import Path


def convert_episode_to_video(episode_dir, output_size="256x256", fps=10, quality=23):
    episode_dir = Path()
    frames_dir = episode_dir / "frames"

    if not frames_dir.exists():
        print(f"⚠ No frames directory in {episode_dir.name}")
        return False

    frame_files = sorted(frames_dir.glob("frame_*.png"))
    if not frame_files:
        print(f"⚠ No frames found in {frames_dir}")
        return False

    output_video = episode_dir / "video.mp4"

    cmd = [
        "ffmpeg",
        "-framerate", str(fps),
        "-pattern_type", "glob",
        "-i", str(frames_dir / "frame_*.png"),
        "-vf", f"scale={output_size}",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", str(quality),
        "-y",
        str(output_video),
    ]

    print(f"Converting {episode_dir.name} ({len(frame_files)} frames)...")
    print(f"  Output: {output_video}")
    print(f"  Size: {output_size} @ {fps}fps")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode == 0:
            file_size = output_video.stat().st_size / (1024 * 1024)
            print(f"✓ Created {output_video.name} ({file_size:.1f}MB)\n")
            return True
        else:
            print(f"✗ Error: {result.stderr}\n")
            return False
    except subprocess.TimeoutExpired:
        print(f"✗ Timeout (took too long)\n")
        return False
    except FileNotFoundError:
        print(f"✗ ffmpeg not found. Install with: sudo apt-get install ffmpeg\n")
        return False


def main():
    outputs_dir = Path("./outputs")

    if not outputs_dir.exists():
        print(f"Error: {outputs_dir} not found")
        sys.exit(1)

    episode_dirs = sorted(outputs_dir.glob("episode_*"))

    if not episode_dirs:
        print(f"No episodes found in {outputs_dir}")
        sys.exit(1)

    print(f"Found {len(episode_dirs)} episodes\n")
    print("=" * 60)
    print("Converting episodes to MP4 videos")
    print("=" * 60 + "\n")

    output_size = "256x256"
    fps = 10
    quality = 23

    if len(sys.argv) > 1:
        output_size = sys.argv[1]
    if len(sys.argv) > 2:
        fps = int(sys.argv[2])
    if len(sys.argv) > 3:
        quality = int(sys.argv[3])

    print(f"Settings: {output_size} @ {fps}fps, quality={quality}\n")

    successful = 0
    failed = 0

    for episode_dir in episode_dirs:
        if (episode_dir / "video.mp4").exists():
            print(f"⊘ {episode_dir.name}/video.mp4 already exists (skipping)\n")
            continue

        if convert_episode_to_video(episode_dir, output_size, fps, quality):
            successful += 1
        else:
            failed += 1

    print("=" * 60)
    print(f"Complete: {successful} succeeded, {failed} failed")
    print("=" * 60)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
