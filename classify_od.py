#!/usr/bin/env python3
import sys
import cv2
from edge_impulse_linux.runner import ImpulseRunner

def main():
    if len(sys.argv) != 3:
        print("使用方式: python3 classify_od.py <model.eim> <image_path>")
        sys.exit(1)

    model_path = sys.argv[1]
    image_path = sys.argv[2]

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"❌ 讀不到圖片: {image_path}")
        sys.exit(1)

    runner = ImpulseRunner(model_path)
    try:
        info = runner.init()
        mp = info.get("model_parameters", {})

        w = mp.get("image_input_width")
        h = mp.get("image_input_height")
        labels = mp.get("labels", [])

        print(f"模型輸入尺寸: {w} x {h}")
        print("Labels:", labels)

        # resize -> grayscale -> float32 -> flatten(16384,)
        img_resized = cv2.resize(img_bgr, (w, h))
        img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        data = img_gray.astype('float32').flatten()

        result = runner.classify(data)
        res = result.get("result", {})

        print("\n=== 推論結果 ===")
        if "classification" in res:
            cls = res["classification"]
            top = max(cls, key=cls.get)
            print("Top:", top, f"{cls[top]:.4f}")
            for k, v in sorted(cls.items(), key=lambda x: x[1], reverse=True):
                print(f"  {k}: {v:.4f}")
        else:
            print(result)

    finally:
        runner.stop()

if __name__ == "__main__":
    main()
