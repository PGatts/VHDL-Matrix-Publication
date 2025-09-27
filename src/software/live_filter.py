import argparse
import platform
import sys
import cv2
import numpy as np
import datetime


def macos_camera_help():
    print("\nCould not open the camera. On macOS you may need to grant camera access to your terminal or Python interpreter:")
    print("  1. Open System Settings -> Privacy & Security -> Camera")
    print("  2. Allow camera access for 'Terminal' (or the app you use) and 'Python' if shown")
    print("  3. Restart Terminal/IDE after granting permission and re-run the script")
    print("If you can't grant access or are running headless (no GUI), try passing --source <video-file> to use a prerecorded video instead.\n")


def parse_args():
    p = argparse.ArgumentParser(description="Live edge filter (grayscale -> blur -> Canny)\nUse --no-display to run without opening windows.")
    p.add_argument('--source', '-s', default=0,
                   help='Camera index (default 0) or path to video file')
    p.add_argument('--no-display', action='store_true', help='Run without opening a GUI window (headless)')
    p.add_argument('--output', '-o', help='Optional output video file to write processed frames')
    p.add_argument('--edge-color', choices=['blue', 'green', 'red'], default='blue',
                   help='Color used to draw detected edges (BGR)')
    return p.parse_args()


def main():
    args = parse_args()

    # Map chosen color to BGR channel index (OpenCV uses BGR ordering)
    color_map = {'blue': 0, 'green': 1, 'red': 2}
    edge_channel = color_map.get(args.edge_color, 0)

    # determine source: int for camera indices, else filename
    src = args.source
    try:
        src_int = int(src)
        src = src_int
    except Exception:
        src = str(src)

    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        # Provide helpful guidance for macOS users and headless fallback
        if platform.system() == 'Darwin':
            macos_camera_help()
        else:
            print("Error: Could not open camera or video source.")
            print("Check that the device index is correct or that the video file exists:", args.source)
        sys.exit(1)

    # Prepare output writer if requested
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        writer = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

    use_display = not args.no_display

    times = []

    try:
        while True:
            start = datetime.datetime.now()
            ret, frame = cap.read()
            if not ret:
                break

            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(gray, (7, 7), 1)

            # Detect edges using Canny
            edges = cv2.Canny(blurred, 40, 100)

            # Create a colored overlay from the Canny edge map.
            overlay = np.zeros_like(frame)
            overlay[:, :, edge_channel] = edges  # set chosen channel

            # Combine original frame with colored edges overlay
            combined = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
            
            end = datetime.datetime.now()
            elapsed = (end - start).total_seconds()
            times.append(elapsed)
            if len(times) > 100:
                times.pop(0)

            if writer is not None:
                writer.write(combined)

            if use_display:
                try:
                    cv2.imshow('Live Filter', combined)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print(f'Average processing time per frame: {np.mean(times):.4f} seconds')
                        break
                except Exception as e:
                    print('Display not available (falling back to --no-display). Error:', e)
                    use_display = False

            
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == '__main__':
    main()