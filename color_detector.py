import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

NAMED_COLORS = {
    "black": (0,0,0),
    "white": (255,255,255),
    "red": (255,0,0),
    "lime": (0,255,0),
    "blue": (0,0,255),
    "yellow": (255,255,0),
    "cyan": (0,255,255),
    "magenta": (255,0,255),
    "gray": (128,128,128),
    "orange": (255,165,0),
    "purple": (128,0,128),
    "brown": (165,42,42),
    "pink": (255,192,203)
}

def rgb_distance(a, b):
    return np.sqrt(np.sum((np.array(a) - np.array(b))**2))

def nearest_color_name(rgb):
    best = None
    best_dist = float('inf')
    for name, val in NAMED_COLORS.items():
        d = rgb_distance(rgb, val)
        if d < best_dist:
            best_dist = d
            best = name
    return best

def extract_dominant_colors(image, k=5, resize_for_speed=True, sample_fraction=1.0):
    img = image.copy()
    if resize_for_speed:
        h, w = img.shape[:2]
        max_dim = 600
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pixels = img_rgb.reshape(-1, 3)

    if sample_fraction < 1.0:
        n = int(len(pixels) * sample_fraction)
        idx = np.random.choice(len(pixels), n, replace=False)
        pixels = pixels[idx]

    Z = np.float32(pixels)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.2)
    attempts = 4
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)

    label_counts = Counter(labels.flatten())
    total_count = sum(label_counts.values())

    results = []
    for i, c in enumerate(centers):
        count = label_counts.get(i, 0)
        percentage = count / total_count
        rgb = tuple(map(int, c))
        results.append((rgb, percentage))

    results.sort(key=lambda x: x[1], reverse=True)
    return results

def plot_palette(color_info, title="Palette"):
    fig, ax = plt.subplots(figsize=(6, 2))
    start = 0.0
    for rgb, pct in color_info:
        rect = plt.Rectangle((start, 0), pct, 1, color=np.array(rgb)/255.0)
        ax.add_patch(rect)
        start += pct
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    plt.title(title)
    plt.show()

def describe_colors(color_info, show_names=True):
    lines = []
    for rgb, pct in color_info:
        name = nearest_color_name(rgb) if show_names else None
        lines.append({
            "rgb": rgb,
            "percentage": round(pct*100, 2),
            "name": name
        })
    return lines


def run_on_image():
    path = input("ادخلي مسار الصورة: ")
    img = cv2.imread(path)
    if img is None:
        print(f"لا يمكن قراءة الصورة: {path}")
        return
    
    colors = extract_dominant_colors(img, k=5, resize_for_speed=True, sample_fraction=0.5)
    desc = describe_colors(colors, show_names=True)
    print("Detected colors:")
    for i, d in enumerate(desc):
        print(f"{i+1}. {d['rgb']} - {d['percentage']}% - {d['name']}")
    plot_palette(colors, title=f"Top {len(colors)} colors in selected image")


def run_on_video():
    src_input = input("ادخل مسار الفيديو أو رقم الكاميرا (0 للكاميرا): ")
    try:
        src = int(src_input)
    except:
        src = src_input
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"لا يمكن فتح مصدر الفيديو {src}")
        return

    k = 5
    process_every_n_frames = 10
    show_overlay = True
    frame_index = 0
    last_desc = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % process_every_n_frames == 0:
            colors = extract_dominant_colors(frame, k=k, resize_for_speed=True, sample_fraction=0.2)
            last_desc = describe_colors(colors, show_names=True)

        display = frame.copy()
        if show_overlay and last_desc:
            h, w = display.shape[:2]
            bar_h = int(h * 0.12)
            bar_y0 = h - bar_h
            x = 0
            for rgb, pct in [(d['rgb'], d['percentage']/100) for d in last_desc]:
                width = max(int(pct * w), 2)
                cv2.rectangle(display, (x, bar_y0), (x + width, h), tuple(map(int, rgb[::-1])), -1)
                x += width
            y = 25
            for i, d in enumerate(last_desc[:3]):
                text = f"{i+1}. {d['name']} {d['rgb']} {d['percentage']}%"
                cv2.putText(display, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
                y += 25

        cv2.imshow("Color Detector", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        frame_index += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    choice = input("photo 1: video/camera 2 ")
    if choice.strip() == "1":
        run_on_image()
    else:
        run_on_video()
